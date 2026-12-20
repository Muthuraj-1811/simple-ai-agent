from __future__ import annotations

import ast
import ipaddress
import math
import operator
import socket
import time
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

_REQUEST_TIMEOUT = 10
_MAX_WEBPAGE_BYTES = 1_000_000
_MAX_WEBPAGE_CHARS = 4000
_MAX_REDIRECTS = 5
_USER_AGENT = "Mozilla/5.0 (compatible; PrivateRAGAgent/1.0)"
_WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
_WIKI_USER_AGENT = "PrivateRAGAgent/1.0 (https://github.com/local/rag-chatbot)"
_MAX_CALC_EXPR_LEN = 1000
_MAX_CALC_INT_BITS = 10_000
_ALLOWED_TEXT_MIME_TYPES = {
    "application/xhtml+xml",
    "application/xml",
    "application/json",
    "application/ld+json",
    "application/rss+xml",
    "application/atom+xml",
}

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snowfall",
    73: "Moderate snowfall",
    75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_MATH_FUNCTIONS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "sqrt": (math.sqrt, (1,)),
    "abs": (abs, (1,)),
    "round": (round, (1, 2)),
    "sin": (math.sin, (1,)),
    "cos": (math.cos, (1,)),
    "tan": (math.tan, (1,)),
    "log": (math.log, (1, 2)),
    "log10": (math.log10, (1,)),
}


def _ensure_real_finite(val: Any) -> int | float:
    """Validate that val is a finite int/float within safe integer magnitude bounds."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError("Expression must evaluate to a real number")
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("Non-finite result")
        return val
    if val.bit_length() > _MAX_CALC_INT_BITS:
        raise ValueError("Result magnitude exceeds safe limit")
    return val


def _eval_math_node(node: ast.AST) -> int | float:
    """Safely evaluate a restricted math AST node."""
    if isinstance(node, ast.Expression):
        return _eval_math_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return _ensure_real_finite(node.value)
        raise ValueError(f"Unsupported constant: {node.value!r}")

    if isinstance(node, ast.Name):
        if node.id in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return _ensure_real_finite(op_fn(_eval_math_node(node.operand)))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _ensure_real_finite(_eval_math_node(node.left))
        right = _ensure_real_finite(_eval_math_node(node.right))
        if isinstance(node.op, ast.Pow):
            if abs(right) > 1000:
                raise ValueError("Exponent magnitude exceeds safe limit (1000)")
            if abs(left) > 1 and right != 0:
                if isinstance(left, int):
                    est_bits = abs(left).bit_length() * abs(float(right))
                    if est_bits > _MAX_CALC_INT_BITS:
                        raise ValueError("Exponentiation result exceeds safe magnitude limit")
                else:
                    est_log10 = abs(float(right)) * math.log10(abs(left))
                    if est_log10 > 308:
                        raise ValueError("Exponentiation result exceeds float range")
        return _ensure_real_finite(op_fn(left, right))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Only simple math function calls are allowed")
        entry = _MATH_FUNCTIONS.get(node.func.id)
        if entry is None:
            raise ValueError(f"Unsupported function: {node.func.id}")
        fn, allowed_arities = entry
        if len(node.args) not in allowed_arities:
            raise ValueError(f"Invalid argument count for {node.func.id}")
        args = [_ensure_real_finite(_eval_math_node(arg)) for arg in node.args]
        if node.func.id == "round" and len(args) == 2:
            if abs(args[1]) > 1000:
                raise ValueError("Round precision exceeds safe limit (1000)")
            args[1] = int(args[1])
        return _ensure_real_finite(fn(*args))

    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def _is_public_ip(ip_str: str) -> bool:
    """Return True only when ip_str parses as a globally routable public IP."""
    cleaned = ip_str.split("%", 1)[0]
    ip = ipaddress.ip_address(cleaned)
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    ):
        return False
    return True


def _validate_public_url(url: str) -> str | None:
    """Validate that url is http(s) and does not resolve to local/private addresses."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return "Blocked URL: only http:// and https:// URLs are allowed."

    hostname = parsed.hostname
    if not hostname:
        return "Invalid URL: missing hostname."

    lowered = hostname.lower().rstrip(".")
    if lowered == "localhost" or lowered.endswith(".localhost") or lowered.endswith(".local"):
        return "Blocked URL: localhost and local network hostnames are not allowed."

    try:
        # Check literal IP hostnames directly first.
        ipaddress.ip_address(lowered)
        if not _is_public_ip(lowered):
            return "Blocked URL: private, loopback, or link-local IP addresses are not allowed."
        return None
    except ValueError:
        pass

    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        return f"Could not resolve hostname '{hostname}': {exc}"

    if not addr_info:
        return f"Could not resolve hostname '{hostname}'."

    for _, _, _, _, sockaddr in addr_info:
        ip_str = sockaddr[0]
        try:
            if not _is_public_ip(ip_str):
                return (
                    f"Blocked URL: '{hostname}' resolves to a private, loopback, "
                    "or non-public IP address."
                )
        except ValueError:
            return f"Blocked URL: invalid resolved IP '{ip_str}'."

    return None


def build_tools_for_user(user_id: int) -> list:
    """Build the 6 LangChain tools scoped to a specific user_id."""

    @tool
    def search_documents(query: str) -> str:
        """Search the current user's private uploaded documents (PDF, TXT, MD, DOCX).

        Always use this tool when the user asks about their uploaded files, notes,
        or private knowledge base.
        """
        from src.store import search_user_docs

        try:
            results = search_user_docs(user_id, query, k=4)
        except Exception as exc:
            return f"Error searching private documents: {exc}"

        if not results:
            return "No matching documents were found in the user's private knowledge base."

        formatted_chunks: list[str] = []
        for item in results:
            filename = str(item.get("filename") or "Unknown")
            page = item.get("page")
            content = str(item.get("content") or "").strip()
            citation = f"[Source: {filename}, p.{page}]" if page is not None else f"[Source: {filename}]"
            formatted_chunks.append(f"{citation}\n{content}")

        return "\n\n".join(formatted_chunks)

    @tool
    def web_search(query: str) -> str:
        """Search the public web via DuckDuckGo for current events or general facts."""
        try:
            from langchain_community.tools import DuckDuckGoSearchRun
            from langchain_community.utilities import DuckDuckGoSearchAPIWrapper

            last_exc: Exception | None = None
            for backend in ("html", "lite", "duckduckgo"):
                try:
                    runner = DuckDuckGoSearchRun(
                        api_wrapper=DuckDuckGoSearchAPIWrapper(backend=backend)
                    )
                    result = runner.run(query)
                    if isinstance(result, str) and result.strip():
                        return result.strip()
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                return f"Web search error: {last_exc}"
            return "No web search results found."
        except Exception as exc:
            return f"Web search error: {exc}"

    @tool
    def wikipedia_lookup(query: str) -> str:
        """Look up encyclopedic background information on Wikipedia."""
        clean_query = query.strip()[:300]
        if not clean_query:
            return "Please provide a Wikipedia search query."

        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": clean_query,
            "gsrlimit": 2,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exchars": 500,
            "exlimit": 2,
            "redirects": 1,
        }
        headers = {"User-Agent": _WIKI_USER_AGENT}

        try:
            resp: requests.Response | None = None
            for attempt in range(3):
                resp = requests.get(
                    _WIKI_API_URL,
                    params=params,
                    headers=headers,
                    timeout=_REQUEST_TIMEOUT,
                )
                if resp.status_code in (429, 502, 503, 504) and attempt < 2:
                    retry_after = resp.headers.get("Retry-After", "")
                    try:
                        delay = min(float(retry_after), 2.0)
                    except ValueError:
                        delay = 0.5 * (attempt + 1)
                    resp.close()
                    time.sleep(max(delay, 0.2))
                    continue
                break

            assert resp is not None
            resp.raise_for_status()
            try:
                data = resp.json()
            except ValueError as exc:
                return f"Wikipedia lookup error: invalid JSON response ({exc})"

            pages = (data.get("query") or {}).get("pages") or {}
            if not pages:
                return "No Wikipedia articles found."

            ordered = sorted(pages.values(), key=lambda p: p.get("index", 999))
            summaries: list[str] = []
            for page in ordered[:2]:
                title = str(page.get("title") or "").strip()
                extract = str(page.get("extract") or "").strip()
                if title and extract:
                    summaries.append(f"Page: {title}\nSummary: {extract}")

            if not summaries:
                return "No Wikipedia articles found."
            combined = "\n\n".join(summaries)
            if len(combined) > 1000:
                return combined[:997].rstrip() + "..."
            return combined
        except requests.RequestException as exc:
            return f"Wikipedia lookup error: {exc}"
        except Exception as exc:
            return f"Wikipedia lookup error: {exc}"

    @tool
    def get_weather(city: str) -> str:
        """Get current weather conditions for a city using Open-Meteo (no API key needed)."""
        clean_city = city.strip()
        if not clean_city:
            return "Please provide a city name."

        try:
            geo_resp = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": clean_city, "count": 1, "language": "en", "format": "json"},
                timeout=_REQUEST_TIMEOUT,
            )
            geo_resp.raise_for_status()
            geo_data = geo_resp.json()
            locations = geo_data.get("results") or []
            if not locations:
                return f"Could not find weather location for '{clean_city}'."

            loc = locations[0]
            lat = loc["latitude"]
            lon = loc["longitude"]
            place_parts = [loc.get("name"), loc.get("admin1"), loc.get("country")]
            place_label = ", ".join(part for part in place_parts if part)

            current_fields = (
                "temperature_2m,relative_humidity_2m,"
                "apparent_temperature,weather_code,wind_speed_10m"
            )
            weather_resp = requests.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": current_fields,
                    "timezone": "auto",
                },
                timeout=_REQUEST_TIMEOUT,
            )
            weather_resp.raise_for_status()
            weather_data = weather_resp.json()
            current = weather_data.get("current") or {}
            if not current:
                return f"Weather data is currently unavailable for {place_label}."

            code = current.get("weather_code")
            condition = _WMO_WEATHER_CODES.get(code, f"Weather code {code}")
            temp = current.get("temperature_2m")
            feels_like = current.get("apparent_temperature")
            humidity = current.get("relative_humidity_2m")
            wind = current.get("wind_speed_10m")

            return (
                f"Current weather in {place_label}: {condition}, "
                f"Temperature: {temp}°C (feels like {feels_like}°C), "
                f"Humidity: {humidity}%, Wind: {wind} km/h."
            )
        except requests.RequestException as exc:
            return f"Weather service request failed: {exc}"
        except Exception as exc:
            return f"Error fetching weather: {exc}"

    @tool
    def calculator(expression: str) -> str:
        """Safely evaluate a math expression (+, -, *, /, //, %, **, sqrt, abs, round, trig, log)."""
        expr = expression.strip()
        if not expr:
            return "Calculator error: empty expression."
        if len(expr) > _MAX_CALC_EXPR_LEN:
            return "Calculator error: expression exceeds maximum length."

        try:
            tree = ast.parse(expr, mode="eval")
            result = _eval_math_node(tree)
            if isinstance(result, float):
                if not math.isfinite(result):
                    return "Calculator error: non-finite result."
                if result.is_integer() and abs(result) < 1e15:
                    return str(int(result))
            return str(result)
        except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
            return f"Calculator error: {exc}"

    @tool
    def read_webpage(url: str) -> str:
        """Fetch and read visible text from a public http:// or https:// webpage (up to 4000 chars)."""
        current_url = url.strip()
        headers = {"User-Agent": _USER_AGENT}

        try:
            response: requests.Response | None = None
            for _ in range(_MAX_REDIRECTS + 1):
                err = _validate_public_url(current_url)
                if err:
                    return err

                response = requests.get(
                    current_url,
                    headers=headers,
                    timeout=_REQUEST_TIMEOUT,
                    allow_redirects=False,
                    stream=True,
                )
                if response.is_redirect or response.is_permanent_redirect:
                    location = response.headers.get("Location")
                    response.close()
                    if not location:
                        return "Error reading webpage: redirect missing Location header."
                    current_url = urljoin(current_url, location)
                    continue
                break
            else:
                return "Error reading webpage: too many redirects."

            assert response is not None
            try:
                response.raise_for_status()

                content_type = (response.headers.get("Content-Type") or "").strip()
                mime = content_type.split(";", 1)[0].strip().lower()
                is_text_mime = (
                    not mime
                    or mime.startswith("text/")
                    or mime in _ALLOWED_TEXT_MIME_TYPES
                    or mime.endswith("+xml")
                    or mime.endswith("+json")
                )
                if not is_text_mime:
                    return (
                        f"Error reading webpage: unsupported Content-Type '{mime}'. "
                        "Only text and HTML pages are supported."
                    )

                chunks: list[bytes] = []
                total_bytes = 0
                for chunk in response.iter_content(chunk_size=8192):
                    if not chunk:
                        continue
                    remaining = _MAX_WEBPAGE_BYTES - total_bytes
                    if remaining <= 0:
                        break
                    chunks.append(chunk[:remaining])
                    total_bytes += min(len(chunk), remaining)
                    if total_bytes >= _MAX_WEBPAGE_BYTES:
                        break
            finally:
                response.close()

            raw_bytes = b"".join(chunks)
            if not mime and b"\x00" in raw_bytes[:1024]:
                return "Error reading webpage: binary content is not supported."

            has_explicit_charset = "charset=" in content_type.lower()
            if has_explicit_charset and response.encoding:
                encoding = response.encoding
            else:
                if getattr(response, "_content", None) in (None, False):
                    response._content = raw_bytes
                encoding = response.apparent_encoding or "utf-8"

            try:
                html_text = raw_bytes.decode(encoding, errors="replace")
            except LookupError:
                html_text = raw_bytes.decode("utf-8", errors="replace")

            soup = BeautifulSoup(html_text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg"]):
                tag.decompose()

            lines = [line.strip() for line in soup.get_text(separator="\n").splitlines()]
            visible_text = "\n".join(line for line in lines if line)
            if not visible_text:
                return "No readable text content found on the webpage."

            if len(visible_text) > _MAX_WEBPAGE_CHARS:
                return visible_text[: _MAX_WEBPAGE_CHARS - 3].rstrip() + "..."
            return visible_text
        except requests.RequestException as exc:
            return f"Error fetching webpage: {exc}"
        except Exception as exc:
            return f"Error parsing webpage: {exc}"

    return [
        search_documents,
        web_search,
        wikipedia_lookup,
        get_weather,
        calculator,
        read_webpage,
    ]
