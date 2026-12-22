"""
토스증권 Open API 어댑터 (실계좌 전용)

공식 문서: https://openapi.tossinvest.com/openapi-docs/overview.md (v1.2.32 기준)
토스에는 모의투자 서버가 없다. 여기서 내는 주문은 모두 실제 주문이다.
봇에서 직접 만들지 말고 core.broker.create_broker()를 쓸 것.
"""

import hashlib
import os
import re
import time
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Dict, Optional

import requests

from core.order_execution import OrderStatusUnknown
from core.price_rules import krw_price, usd_price
from core.state import file_lock, read_json, state_path, write_json

BASE_URL = 'https://openapi.tossinvest.com'
DEFAULT_KEY_FILE = r'D:\Keys\sentirax.env.txt'
HTTP_TIMEOUT = 10
KST = timezone(timedelta(hours=9))
TOKEN_MARGIN_SECONDS = 300
# 멱등 키는 10분간 유효하다. 그 뒤에 재전송하면 새 주문이 되므로 훨씬 일찍 멈춘다.
ORDER_RETRY_SECONDS = 120
HIGH_VALUE_KRW = 100_000_000
FINAL_STATUSES = {'FILLED', 'CANCELED', 'REJECTED'}


class TossAPIError(Exception):
    def __init__(self, message: str, status: int = 0, code: str = ''):
        super().__init__(message)
        self.status = status
        self.code = code


def load_credentials() -> tuple[str, str]:
    """
    (client_id, client_secret)를 읽는다.

    환경 변수 TOSS_CLIENT_ID / TOSS_CLIENT_SECRET이 있으면 그것을, 없으면 키 파일
    (TOSS_KEY_FILE, 기본 D:\\Keys\\sentirax.env.txt)을 쓴다. 키 파일에서는 이 두 항목만
    읽고 PAPER_TRADING 같은 다른 항목은 무시한다.
    """
    names = ('CLIENT_ID', 'CLIENT_SECRET')
    found = {n: os.environ[f'TOSS_{n}'] for n in names if os.environ.get(f'TOSS_{n}')}

    path = os.environ.get('TOSS_KEY_FILE') or DEFAULT_KEY_FILE
    if len(found) < 2 and os.path.exists(path):
        found = {}
        with open(path, encoding='utf-8-sig') as f:
            for line in f:
                name, sep, value = line.partition('=')
                key = re.sub(r'\W+', '_', name.strip().upper()).removeprefix('TOSS_')
                value = value.strip().strip('"\'')
                if sep and key in names and value:
                    found[key] = value

    missing = [n for n in names if n not in found]
    if missing:
        raise TossAPIError(f"토스 API 키가 없습니다: {', '.join(missing)} (키 파일: {path})")
    return found['CLIENT_ID'], found['CLIENT_SECRET']


def mask_account(account_no: str) -> str:
    return '*' * max(0, len(account_no) - 3) + account_no[-3:]


class TossTradingAPI:
    paper_trading = False

    def __init__(self, client_id: str, client_secret: str, account_seq: Optional[str] = None,
                 session=None, sleep=time.sleep, now=time.time):
        self._client_id = client_id
        self._client_secret = client_secret
        self._wanted_account = account_seq
        self._account_seq: Optional[str] = None
        self._token: Optional[str] = None
        self._http = session or requests.Session()
        self._sleep = sleep
        self._now = now

    # ── 토큰 ────────────────────────────────────────────────────────────

    def _load_token(self, rejected: Optional[str] = None):
        """
        공유 파일의 토큰을 쓰고, 없거나 만료됐거나 방금 거부된 토큰이면 새로 발급한다.

        토큰은 클라이언트당 1개만 유효해서, 봇마다 따로 발급하면 서로의 토큰을 죽인다.
        """
        path = state_path('toss_token.json')
        owner = hashlib.sha256(self._client_id.encode()).hexdigest()
        with file_lock(path):
            try:
                saved = read_json(path) or {}
            except ValueError:
                saved = {}
            if (saved.get('owner') == owner and saved.get('token') != rejected
                    and saved.get('expires_at', 0) - TOKEN_MARGIN_SECONDS > self._now()):
                self._token = saved['token']
                return
            issued = self._issue_token()
            self._token = issued['access_token']
            write_json(path, {'owner': owner, 'token': self._token,
                              'expires_at': self._now() + float(issued['expires_in'])})

    def _issue_token(self) -> dict:
        try:
            r = self._http.request('POST', f'{BASE_URL}/oauth2/token', timeout=HTTP_TIMEOUT, data={
                'grant_type': 'client_credentials',
                'client_id': self._client_id,
                'client_secret': self._client_secret,
            })
            body = r.json()
        except (requests.RequestException, ValueError) as e:
            raise TossAPIError(f"토큰 발급 요청 실패 ({type(e).__name__})") from None
        if r.status_code != 200 or 'access_token' not in body:
            error = body.get('error')
            code = error.get('code', '') if isinstance(error, dict) else str(error or '')
            hint = self._ip_hint() if r.status_code == 403 else ''
            raise TossAPIError(f"토큰 발급 실패: HTTP {r.status_code} {code}{hint}",
                               r.status_code, code)
        return body

    @staticmethod
    def _ip_hint() -> str:
        return ("\n  → 이 PC의 공인 IP가 등록되지 않았습니다. "
                "토스증권 WTS 설정 > Open API > 허용 IP 관리에서 등록하세요.")

    # ── HTTP ────────────────────────────────────────────────────────────

    def _send(self, method: str, path: str, params=None, body=None, deadline=None):
        """
        한 번 보내고 (결과, 오류)를 돌려준다. 토큰이 무효면 갱신해서 다시 보낸다.
        서버가 처리했는지 알 수 없는 오류는 status가 0이거나 5xx다.
        """
        for attempt in range(3):
            token = self._token
            headers = {'Authorization': f'Bearer {token}'}
            if self._account_seq is not None:
                headers['X-Tossinvest-Account'] = self._account_seq
            try:
                r = self._http.request(method, BASE_URL + path, headers=headers, params=params,
                                       json=body, timeout=HTTP_TIMEOUT)
            except requests.RequestException as e:
                return None, TossAPIError(f"통신 오류 ({type(e).__name__})")
            if r.status_code == 401 and attempt < 2:
                self._load_token(rejected=token)
                if deadline is not None and self._now() > deadline:
                    return None, TossAPIError("토큰 갱신이 오래 걸려 다시 보내지 않음")
                continue
            break

        try:
            data = r.json()
        except ValueError:
            data = None
        if 200 <= r.status_code < 300:
            if isinstance(data, dict) and 'result' in data:
                return data['result'], None
            return None, TossAPIError("응답을 해석할 수 없음")

        error = data.get('error') if isinstance(data, dict) else None
        error = error if isinstance(error, dict) else {}
        code = error.get('code', '')
        hint = self._ip_hint() if code == 'ip-not-allowed' else ''
        failure = TossAPIError(f"HTTP {r.status_code} {code}: {error.get('message', '')}{hint}",
                               r.status_code, code)
        try:
            failure.retry_after = max(1.0, float(r.headers.get('Retry-After', 1)))
        except ValueError:
            failure.retry_after = 1.0
        return None, failure

    def _call(self, method: str, path: str, params=None, body=None):
        """조회·취소용. 일시 오류는 재시도하고, 끝내 실패하면 TossAPIError."""
        for attempt in range(3):
            result, error = self._send(method, path, params, body)
            if error is None:
                return result
            if error.status == 429:
                wait = error.retry_after
            elif error.status == 0 or error.status >= 500:
                wait = 1.0
            else:
                break
            if attempt == 2 or wait > 60:
                break
            self._sleep(wait)
        raise error

    # ── 인증·계좌 ───────────────────────────────────────────────────────

    def get_accounts(self) -> list:
        return self._call('GET', '/api/v1/accounts')

    def authenticate(self) -> bool:
        """토큰을 준비하고 거래 계좌를 정한다."""
        try:
            self._load_token()
            accounts = self.get_accounts()
            self._select_account(accounts)
        except (TossAPIError, OSError, KeyError, TypeError) as e:
            print(f"❌ 토스증권 연결 실패: {e}")
            return False
        return True

    def _select_account(self, accounts: list):
        if self._wanted_account:
            matches = [a for a in accounts if str(a['accountSeq']) == str(self._wanted_account)]
            if not matches:
                raise TossAPIError("TOSS_ACCOUNT_SEQ와 일치하는 계좌가 없습니다.")
        else:
            matches = accounts
        if len(matches) != 1:
            listing = ', '.join(f"{mask_account(a['accountNo'])}(accountSeq={a['accountSeq']})"
                                for a in accounts) or '없음'
            raise TossAPIError(f"거래할 계좌를 정할 수 없습니다. TOSS_ACCOUNT_SEQ로 지정하세요. "
                               f"계좌: {listing}")
        self._account_seq = str(matches[0]['accountSeq'])
        print(f"✅ 토스증권 실계좌 연결: {mask_account(matches[0]['accountNo'])}")

    # ── 조회 ────────────────────────────────────────────────────────────

    def _query(self, what: str, read):
        """실패를 '없음'과 구분할 수 있도록 None으로 돌려준다."""
        try:
            return read()
        except (TossAPIError, OSError, KeyError, TypeError, AttributeError, ValueError,
                InvalidOperation) as e:
            print(f"  ⚠️  {what} 조회 실패: {e}")
            return None

    def _holdings(self, country: str) -> Dict[str, int]:
        result = self._call('GET', '/api/v1/holdings')
        # 지정가 주문은 정수 수량만 되므로 소수점 아래는 다루지 않는다
        quantities = {i['symbol']: int(Decimal(i['quantity'])) for i in result['items']
                      if i['marketCountry'] == country}
        return {symbol: qty for symbol, qty in quantities.items() if qty > 0}

    def get_holdings(self) -> Optional[Dict[str, int]]:
        return self._query('미국 보유주식', lambda: self._holdings('US'))

    def get_holdings_domestic(self) -> Optional[Dict[str, int]]:
        return self._query('국내 보유주식', lambda: self._holdings('KR'))

    def get_holding_qty(self, ticker: str) -> int:
        holdings = self.get_holdings()
        return -1 if holdings is None else holdings.get(ticker, 0)

    def get_holding_qty_domestic(self, ticker: str) -> int:
        holdings = self.get_holdings_domestic()
        return -1 if holdings is None else holdings.get(ticker, 0)

    def _summary(self, currency: str) -> Dict[str, float]:
        cash = Decimal(self._call('GET', '/api/v1/buying-power',
                                  params={'currency': currency.upper()})['cashBuyingPower'])
        amount = self._call('GET', '/api/v1/holdings')['marketValue']['amount']
        stocks = Decimal(amount.get(currency) or 0)
        return {f'total_{currency}': float(cash + stocks), f'available_{currency}': float(cash)}

    def get_account_summary(self) -> Optional[Dict[str, float]]:
        return self._query('달러 잔고', lambda: self._summary('usd'))

    def get_account_summary_domestic(self) -> Optional[Dict[str, float]]:
        return self._query('원화 잔고', lambda: self._summary('krw'))

    # ── 주문 ────────────────────────────────────────────────────────────

    def order_buy(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('BUY', ticker, quantity, usd_price(price))

    def order_sell(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('SELL', ticker, quantity, usd_price(price))

    def order_buy_domestic(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('BUY', ticker, quantity, krw_price(price), domestic=True)

    def order_sell_domestic(self, ticker: str, quantity: int, price: float = 0) -> Optional[dict]:
        return self._order('SELL', ticker, quantity, krw_price(price), domestic=True)

    def _order(self, side: str, ticker: str, quantity: int, price, domestic: bool = False):
        """접수되면 주문번호, 거부되면 None. 알 수 없으면 OrderStatusUnknown."""
        if quantity <= 0 or quantity != int(quantity) or price <= 0:
            print(f"❌ 잘못된 주문: {side} {ticker} 수량={quantity} 가격={price}")
            return None
        if domestic and quantity * price >= HIGH_VALUE_KRW:
            print(f"❌ {side} {ticker}: 1억원 이상 주문은 자동으로 보내지 않습니다.")
            return None

        body = {
            'clientOrderId': f'stx-{uuid.uuid4().hex}',
            'symbol': ticker,
            'side': side,
            'orderType': 'LIMIT',
            'quantity': str(int(quantity)),
            'price': str(price),
        }
        print(f"📨 [실주문] {side} {ticker} {int(quantity)}주 @ {price}")

        deadline = self._now() + ORDER_RETRY_SECONDS
        delay = 1.0
        ambiguous = False    # 한 번이라도 접수됐을 가능성이 있었는가
        try:
            while True:
                try:
                    result, error = self._send('POST', '/api/v1/orders', body=body,
                                               deadline=deadline)
                    if error is None and not (isinstance(result, dict) and result.get('orderId')):
                        error = TossAPIError("응답에 주문번호가 없음")
                except (TossAPIError, OSError) as e:
                    # 401 뒤 토큰 갱신 실패: 이번 요청은 처리되지 않았다
                    print(f"  ❌ 토큰 갱신 실패: {e}")
                    break
                if error is None:
                    print(f"  ✅ 접수: 주문번호 {result['orderId']}")
                    return {'output': {'ODNO': result['orderId']}}

                print(f"  ⚠️  {error}")
                wait = delay
                if error.status == 429:
                    wait = error.retry_after
                elif (error.status == 0 or error.status >= 500
                      or error.code == 'request-in-progress'):
                    ambiguous = True
                else:
                    break
                if self._now() + wait > deadline:
                    break
                self._sleep(wait)
                if self._now() > deadline:
                    break    # 절전 등으로 멈춰 있었다. 멱등 키가 만료됐을 수 있어 다시 보내지 않는다
                delay = min(delay * 2, 10.0)
        except KeyboardInterrupt:
            unknown = OrderStatusUnknown(ticker, side)
            unknown.interrupted = True
            raise unknown from None

        if ambiguous:
            raise OrderStatusUnknown(ticker, side)
        return None

    def find_order(self, side: str, ticker: str, qty: int, price: float, sent_at: float,
                   domestic: bool = False):
        """
        주문번호를 받지 못한 주문을 목록에서 찾는다.

        Returns: 주문 dict / False(접수된 적 없음) / None(판단할 수 없음)
        """
        wanted = Decimal(krw_price(price)) if domestic else Decimal(usd_price(price))
        since = datetime.fromtimestamp(sent_at, KST) - timedelta(days=1)

        def read():
            found = {}
            for status in ('OPEN', 'CLOSED'):
                params = {'status': status, 'symbol': ticker, 'from': f'{since:%Y-%m-%d}'}
                if status == 'CLOSED':
                    params['limit'] = 100
                while True:
                    result = self._call('GET', '/api/v1/orders', params=params)
                    for o in result['orders']:
                        if (o['symbol'] == ticker and o['side'] == side and o['price'] is not None
                                and Decimal(o['quantity']) == qty and Decimal(o['price']) == wanted):
                            found[o['orderId']] = datetime.fromisoformat(o['orderedAt']).timestamp()
                    if not result.get('hasNext'):
                        break
                    params = {**params, 'cursor': result['nextCursor']}
            return found

        found = self._query('주문 목록', read)
        if found is None:
            return None
        recent = [number for number, at in found.items() if at >= sent_at - 60]
        if len(recent) == 1:
            return {'output': {'ODNO': recent[0]}}
        # 후보가 여럿이거나, 시각만 다른 같은 주문이 있으면(PC 시계 오차) 단정하지 않는다
        return None if found else False

    # ── 체결·취소 ───────────────────────────────────────────────────────

    def get_order_fill(self, order_no: str, domestic: bool = False) -> Optional[dict]:
        def read():
            order = self._call('GET', f'/api/v1/orders/{order_no}')
            execution = order['execution']
            average = execution.get('averageFilledPrice')
            return {
                'filled_qty': int(Decimal(execution['filledQuantity'])),
                'avg_price': float(average) if average is not None else None,
                'final': order['status'] in FINAL_STATUSES,
            }
        return self._query('체결', read)

    def cancel_order(self, order: dict, ticker: str, qty: int, price: float,
                     domestic: bool = False) -> bool:
        """
        취소를 요청하고 원주문이 끝날 때까지 확인한다.

        True는 '주문이 더는 살아 있지 않다'는 뜻이다. 그 사이 체결됐을 수 있으므로
        체결량은 get_order_fill로 다시 확인해야 한다.
        """
        order_no = order['output']['ODNO']
        try:
            self._call('POST', f'/api/v1/orders/{order_no}/cancel', body={})
        except (TossAPIError, OSError) as e:
            # 이미 체결·취소됐거나 응답만 못 받았을 수 있다. 원주문 상태로 판단한다.
            print(f"  ⚠️  취소 요청: {e}")

        for attempt in range(10):
            fill = self.get_order_fill(order_no, domestic=domestic)
            if fill and fill['final']:
                return True
            self._sleep(1.0)
        return False
