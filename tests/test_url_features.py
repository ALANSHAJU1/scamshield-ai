import math

import pytest

from src.features.url_features import (
    extract_url_features,
    calculate_entropy,
    is_ip_address,
    validate_url
)


# ==================================================
# FEATURE COUNT
# ==================================================

def test_feature_count():

    url = "https://login.example.com/verify?id=123"

    features = extract_url_features(url)

    assert isinstance(features, dict)

    assert len(features) == 35


# ==================================================
# BASIC URL FEATURES
# ==================================================

def test_basic_url_features():

    features = extract_url_features(
        "https://login.example.com/verify?id=123"
    )

    assert features["url_length"] == 39

    assert features["hostname_length"] == 17

    assert features["digit_count"] == 3

    assert features["letter_count"] == 28

    assert features["special_char_count"] == 8

    assert features["is_https"] == 1

    assert features["subdomain_count"] == 1


# ==================================================
# IP ADDRESS DETECTION
# ==================================================

def test_ip_address_detection():

    assert is_ip_address("192.0.2.1") == 1

    assert is_ip_address("2001:db8::1") == 1

    assert is_ip_address("example.com") == 0


def test_ipv4_url():

    features = extract_url_features(
        "http://192.0.2.1/login"
    )

    assert features["is_domain_ip"] == 1


def test_ipv6_url():

    features = extract_url_features(
        "http://[2001:db8::1]/login"
    )

    assert features["is_domain_ip"] == 1


# ==================================================
# SHANNON ENTROPY
# ==================================================

def test_entropy():

    assert calculate_entropy("aaaa") == 0.0

    assert calculate_entropy("aabb") == 1.0

    assert calculate_entropy("abcd") == 2.0

    assert calculate_entropy("") == 0.0

    assert calculate_entropy("abc") == pytest.approx(
        1.5849625
    )


# ==================================================
# CHARACTER RATIOS
# ==================================================

def test_character_ratios():

    features = extract_url_features(
        "https://login.example.com/verify?id=123"
    )

    total_ratio = (
        features["digit_ratio"]
        + features["letter_ratio"]
        + features["special_char_ratio"]
    )

    assert total_ratio == pytest.approx(1.0)


# ==================================================
# DOMAIN AND SUBDOMAIN FEATURES
# ==================================================

def test_subdomain_count():

    features = extract_url_features(
        "https://secure.login.example.co.uk"
    )

    assert features["subdomain_count"] == 2


# ==================================================
# PERCENT ENCODING
# ==================================================

def test_percent_encoding():

    features = extract_url_features(
        "https://example.com/%61%62%63"
    )

    assert features["encoded_char_count"] == 3

    assert features["has_encoding"] == 1

    assert features["percent_count"] == 3


def test_no_percent_encoding():

    features = extract_url_features(
        "https://example.com"
    )

    assert features["encoded_char_count"] == 0

    assert features["has_encoding"] == 0

    assert features["encoding_ratio"] == 0.0


# ==================================================
# PUNYCODE DETECTION
# ==================================================

def test_punycode():

    features = extract_url_features(
        "https://xn--bcher-kva.example"
    )

    assert features["has_punycode"] == 1


# ==================================================
# PATH FEATURES
# ==================================================

def test_path_depth():

    features = extract_url_features(
        "https://example.com/account/security/verify"
    )

    assert features["path_depth"] == 3


def test_empty_path():

    features = extract_url_features(
        "https://example.com"
    )

    assert features["path_depth"] == 0

    assert features["path_length"] == 0

    assert features["path_entropy"] == 0.0


# ==================================================
# QUERY FEATURES
# ==================================================

def test_query_parameters():

    features = extract_url_features(
        "https://example.com?id=123&status=active"
    )

    assert features["query_param_count"] == 2

    assert features["has_query"] == 1


def test_no_query_parameters():

    features = extract_url_features(
        "https://example.com"
    )

    assert features["query_param_count"] == 0

    assert features["has_query"] == 0

    assert features["query_entropy"] == 0.0


def test_blank_query_parameter():

    features = extract_url_features(
        "https://example.com?id="
    )

    assert features["query_param_count"] == 1


# ==================================================
# SUSPICIOUS KEYWORDS
# ==================================================

def test_suspicious_keywords():

    features = extract_url_features(
        "https://login.example.com/verify"
    )

    assert features["suspicious_keyword_count"] == 2


def test_case_insensitive_keywords():

    features = extract_url_features(
        "https://example.com/LOGIN/VERIFY"
    )

    assert features["suspicious_keyword_count"] == 2


# ==================================================
# FEATURE SCHEMA CONSISTENCY
# ==================================================

def test_feature_schema():

    features1 = extract_url_features(
        "https://example.com"
    )

    features2 = extract_url_features(
        "http://192.0.2.1/login"
    )

    assert len(features1) == 35

    assert len(features2) == 35

    assert list(features1.keys()) == list(features2.keys())


# ==================================================
# NUMERICAL FEATURE VALIDATION
# ==================================================

def test_feature_values_are_numeric():

    features = extract_url_features(
        "https://login.example.com/verify?id=123"
    )

    for value in features.values():

        assert isinstance(value, (int, float))


def test_feature_values_are_finite():

    features = extract_url_features(
        "https://example.com"
    )

    for value in features.values():

        assert math.isfinite(value)


def test_feature_values_are_non_negative():

    features = extract_url_features(
        "https://login.example.com/verify?id=123"
    )

    for value in features.values():

        assert value >= 0


# ==================================================
# VALID URL TESTING
# ==================================================

@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://example.com",
        "https://example.com:443",
        "http://192.0.2.1/login",
        "http://[2001:db8::1]/login",
        "https://example.com?id=123"
    ]
)
def test_valid_urls(url):

    parsed_url = validate_url(url)

    assert parsed_url.hostname is not None

    features = extract_url_features(url)

    assert len(features) == 35


# ==================================================
# INVALID URL TESTING
# ==================================================

@pytest.mark.parametrize(
    "url",
    [
        "",
        None,
        12345,
        "hello world",
        "example.com",
        "ftp://example.com",
        "https://",
        "https://example.com:99999",
        "https://example.com:abc",
        "https://example.com/a b",
        "https://example.com/\nlogin",
        "https://example.com/\tlogin",
        "http://[2001:db8::1",
        "https://example.com/\x00",
        "https://example.com/" + "a" * 16384,
        "[https://example.com](https://example.com)"
    ]
)
def test_invalid_urls(url):

    with pytest.raises(ValueError):

        extract_url_features(url)