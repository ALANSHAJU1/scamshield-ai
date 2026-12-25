import math
import re
import ipaddress

from collections import Counter
from urllib.parse import urlparse, parse_qsl, ParseResult

import tldextract


# ==================================================
# CONFIGURATION
# ==================================================

MAX_URL_LENGTH = 16384

DOMAIN_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=()
)

SUSPICIOUS_KEYWORDS = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "password",
    "confirm",
    "signin",
    "bank",
    "wallet",
    "payment",
    "reset"
)

PERCENT_ENCODING_PATTERN = re.compile(
    r"%[0-9a-fA-F]{2}"
)


# ==================================================
# URL VALIDATION
# ==================================================

def validate_url(url: str) -> ParseResult:
    """Validate and parse an HTTP or HTTPS URL."""

    if not isinstance(url, str):
        raise ValueError("URL must be a string")

    if not url.strip():
        raise ValueError("URL cannot be empty")

    if len(url) > MAX_URL_LENGTH:
        raise ValueError("URL exceeds maximum allowed length")

    if any(char.isspace() for char in url):
        raise ValueError("URL must not contain whitespace")

    if any(ord(char) < 32 or ord(char) == 127 for char in url):
        raise ValueError("URL contains control characters")

    try:
        parsed_url = urlparse(url)

        hostname = parsed_url.hostname

        # Accessing the port triggers port validation.
        _ = parsed_url.port

    except ValueError as exc:
        raise ValueError("Malformed URL") from exc

    if parsed_url.scheme not in ("http", "https"):
        raise ValueError(
            "Only HTTP and HTTPS URLs are supported"
        )

    if not hostname:
        raise ValueError("URL must contain a hostname")

    return parsed_url


# ==================================================
# IP ADDRESS DETECTION
# ==================================================

def is_ip_address(hostname: str) -> int:
    """Return 1 if the hostname is an IP address."""

    try:
        ipaddress.ip_address(hostname)
        return 1

    except ValueError:
        return 0


# ==================================================
# SHANNON ENTROPY
# ==================================================

def calculate_entropy(text: str) -> float:
    """Calculate Shannon character entropy."""

    if not text:
        return 0.0

    character_counts = Counter(text)

    total_characters = len(text)

    entropy = 0.0

    for count in character_counts.values():

        probability = count / total_characters

        entropy -= probability * math.log2(probability)

    return entropy


# ==================================================
# MAIN FEATURE EXTRACTION FUNCTION
# ==================================================

def extract_url_features(
    url: str
) -> dict[str, int | float]:
    """Extract 35 numerical lexical features from a URL."""

    # Validate and parse URL
    parsed_url = validate_url(url)

    hostname = parsed_url.hostname or ""
    path = parsed_url.path
    query = parsed_url.query

    # Extract domain information
    domain_result = DOMAIN_EXTRACTOR(hostname)

    # Calculate reusable values
    url_length = len(url)

    lowercase_url = url.lower()

    digit_count = sum(
        char.isdigit() for char in url
    )

    letter_count = sum(
        char.isalpha() for char in url
    )

    special_char_count = sum(
        not char.isalnum() for char in url
    )

    encoded_char_count = len(
        PERCENT_ENCODING_PATTERN.findall(url)
    )

    subdomain_count = (
        len(domain_result.subdomain.split("."))
        if domain_result.subdomain
        else 0
    )

    query_parameters = parse_qsl(
        query,
        keep_blank_values=True
    )

    features = {

        # 1. Length features (6)

        "url_length": url_length,

        "hostname_length": len(hostname),

        "path_length": len(path),

        "query_length": len(query),

        "domain_length": len(domain_result.domain),

        "suffix_length": len(domain_result.suffix),


        # 2. Character count features (11)

        "digit_count": digit_count,

        "letter_count": letter_count,

        "special_char_count": special_char_count,

        "dot_count": url.count("."),

        "hyphen_count": url.count("-"),

        "slash_count": url.count("/"),

        "at_count": url.count("@"),

        "percent_count": url.count("%"),

        "question_mark_count": url.count("?"),

        "equals_count": url.count("="),

        "ampersand_count": url.count("&"),


        # 3. Character ratio features (3)

        "digit_ratio": digit_count / url_length,

        "letter_ratio": letter_count / url_length,

        "special_char_ratio": (
            special_char_count / url_length
        ),


        # 4. Domain structure features (1)

        "subdomain_count": subdomain_count,


        # 5. Protocol and IP features (2)

        "is_https": int(
            parsed_url.scheme == "https"
        ),

        "is_domain_ip": is_ip_address(hostname),


        # 6. Suspicious keyword features (1)

        "suspicious_keyword_count": sum(
            keyword in lowercase_url
            for keyword in SUSPICIOUS_KEYWORDS
        ),


        # 7. Entropy features (4)

        "url_entropy": calculate_entropy(url),

        "hostname_entropy": calculate_entropy(hostname),

        "path_entropy": calculate_entropy(path),

        "query_entropy": calculate_entropy(query),


        # 8. Obfuscation features (4)

        "encoded_char_count": encoded_char_count,

        "has_encoding": int(encoded_char_count > 0),

        "encoding_ratio": encoded_char_count / url_length,

        "has_punycode": int(
            any(
                part.startswith("xn--")
                for part in hostname.split(".")
            )
        ),


        # 9. Path and query features (3)

        "has_query": int(bool(query)),

        "path_depth": sum(
            bool(segment)
            for segment in path.split("/")
        ),

        "query_param_count": len(query_parameters),
    }

    return features