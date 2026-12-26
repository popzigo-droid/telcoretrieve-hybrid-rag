"""Telecom domain glossary, acronym expansion, and specification entity extractors.

Covers 3GPP (5G NR / 5GC / LTE), ITU-T (G-series / Y-series / Q-series),
O-RAN Alliance, TM Forum Open APIs, and GSMA CAMARA terminology.
Pure Python standard library implementation.
"""

from __future__ import annotations

import re
from typing import Dict, List, Set, Tuple

# Canonical telecom acronym -> expanded canonical phrase(s)
TELECOM_ACRONYMS: Dict[str, List[str]] = {
    "5G": ["fifth generation", "5g system"],
    "5GC": ["5g core network", "5g core"],
    "5GS": ["5g system"],
    "5G-GUTI": ["5g globally unique temporary identifier"],
    "5QI": ["5g qos identifier", "qos identifier"],
    "AMF": ["access and mobility management function"],
    "ARP": ["allocation and retention priority"],
    "ASN.1": ["abstract syntax notation one"],
    "AUSF": ["authentication server function"],
    "BWP": ["bandwidth part"],
    "CA": ["carrier aggregation"],
    "CAMARA": ["telco global api alliance", "network api"],
    "CN": ["core network"],
    "CP": ["control plane", "cyclic prefix"],
    "CSI": ["channel state information"],
    "CU": ["central unit", "gnb-cu"],
    "DC": ["dual connectivity"],
    "DL": ["downlink"],
    "DNN": ["data network name"],
    "DRB": ["data radio bearer"],
    "DRX": ["discontinuous reception"],
    "DU": ["distributed unit", "gnb-du"],
    "E2AP": ["e2 application protocol"],
    "E2SM": ["e2 service model"],
    "EPC": ["evolved packet core"],
    "EPS": ["evolved packet system"],
    "F1AP": ["f1 application protocol"],
    "FR1": ["frequency range 1", "sub-6 ghz"],
    "FR2": ["frequency range 2", "millimeter wave"],
    "GBR": ["guaranteed bit rate"],
    "GFBR": ["guaranteed flow bit rate"],
    "GNB": ["next generation nodeb", "nr base station"],
    "HARQ": ["hybrid automatic repeat request"],
    "HO": ["handover"],
    "IE": ["information element"],
    "IMEI": ["international mobile equipment identity"],
    "IMSI": ["international mobile subscriber identity"],
    "ITU-T": ["international telecommunication union telecommunication standardization sector"],
    "KPM": ["key performance measurement"],
    "L1": ["layer 1", "physical layer"],
    "L2": ["layer 2", "mac rlc pdcp"],
    "L3": ["layer 3", "rrc layer"],
    "MAC": ["medium access control"],
    "MIB": ["master information block"],
    "MIMO": ["multiple input multiple output"],
    "MFBR": ["maximum flow bit rate"],
    "NAS": ["non-access stratum"],
    "NEF": ["network exposure function"],
    "NF": ["network function"],
    "NGAP": ["ng application protocol"],
    "NG-RAN": ["next generation radio access network"],
    "NR": ["new radio", "5g nr"],
    "NRF": ["network repository function"],
    "NSSF": ["network slice selection function"],
    "O-RAN": ["open radio access network", "open ran"],
    "OFDM": ["orthogonal frequency division multiplexing"],
    "OLT": ["optical line terminal"],
    "ONU": ["optical network unit"],
    "PCF": ["policy control function"],
    "PDB": ["packet delay budget"],
    "PDCP": ["packet data convergence protocol"],
    "PDU": ["protocol data unit"],
    "PER": ["packet error rate"],
    "PLMN": ["public land mobile network"],
    "PON": ["passive optical network"],
    "PRACH": ["physical random access channel"],
    "PRB": ["physical resource block"],
    "PUCCH": ["physical uplink control channel"],
    "PUSCH": ["physical uplink shared channel"],
    "QCI": ["qos class identifier"],
    "QFI": ["qos flow identifier"],
    "QOD": ["quality on demand"],
    "QOS": ["quality of service"],
    "RACH": ["random access channel"],
    "RAN": ["radio access network"],
    "RB": ["resource block", "radio bearer"],
    "RIC": ["ran intelligent controller"],
    "NEAR-RT RIC": ["near real time ran intelligent controller"],
    "NON-RT RIC": ["non real time ran intelligent controller"],
    "RLC": ["radio link control"],
    "RLF": ["radio link failure"],
    "RRC": ["radio resource control"],
    "RRM": ["radio resource management"],
    "RSRP": ["reference signal received power"],
    "RSRQ": ["reference signal received quality"],
    "RU": ["radio unit", "o-ru"],
    "S-NSSAI": ["single network slice selection assistance information"],
    "SBA": ["service based architecture"],
    "SCS": ["subcarrier spacing"],
    "SD": ["slice differentiator"],
    "SDAP": ["service data adaptation protocol"],
    "SIB": ["system information block"],
    "SIB1": ["system information block type 1"],
    "SINR": ["signal to interference plus noise ratio"],
    "SMF": ["session management function"],
    "SRB": ["signalling radio bearer", "signaling radio bearer"],
    "SSB": ["synchronization signal block"],
    "SST": ["slice service type"],
    "SUCI": ["subscription concealed identifier"],
    "SUPI": ["subscription permanent identifier"],
    "TA": ["tracking area", "timing advance"],
    "TAC": ["tracking area code"],
    "TDD": ["time division duplex"],
    "TMF": ["tm forum"],
    "TMF620": ["product catalog management api"],
    "TMF622": ["product ordering management api"],
    "TMF641": ["service ordering management api"],
    "TMF642": ["alarm management api"],
    "TTI": ["transmission time interval"],
    "UDM": ["unified data management"],
    "UDR": ["unified data repository"],
    "UE": ["user equipment"],
    "UL": ["uplink"],
    "UP": ["user plane"],
    "UPF": ["user plane function"],
    "URLLC": ["ultra reliable low latency communications"],
    "XNAP": ["xn application protocol"],
    "50G-PON": ["50 gigabit capable passive optical network", "higher speed passive optical network"],
}

# Reverse lookup: normalized expansion phrase -> acronym(s)
_REVERSE_EXPANSIONS: Dict[str, List[str]] = {}
for _acr, _phrases in TELECOM_ACRONYMS.items():
    for _p in _phrases:
        _REVERSE_EXPANSIONS.setdefault(_p.lower(), []).append(_acr)

# Regex patterns for telecom specification structure & technical entities
SPEC_ID_RE = re.compile(
    r"\b("
    r"(?:3GPP\s+)?T[SR]\s*\d{2}\.\d{3}"
    r"|(?:ITU-T\s+)?[A-Z]\.\d{3,4}(?:\.\d+)?"
    r"|TMF\s*\d{3}"
    r"|O-RAN\.WG\d+\.[A-Za-z0-9._-]+"
    r"|CAMARA-[A-Za-z0-9_-]+"
    r"|RFC\s*\d{3,5}"
    r")\b",
    re.IGNORECASE,
)

CLAUSE_REF_RE = re.compile(
    r"(?:§|clause|section|subclause|table|figure)\s*([A-Z]?\d+(?:\.\d+)+(?:-\d+)?)",
    re.IGNORECASE,
)

# Standalone numeric/unit/timer tokens (e.g. 30 kHz, 100 MHz, T300, 49.7664 Gbit/s, 10^-5, 5QI 82, mu = 2)
NUMERIC_UNIT_RE = re.compile(
    r"\b("
    r"T\d{3,4}[a-z]?"
    r"|N\d{3,4}"
    r"|SRB\d+"
    r"|DRB\d*"
    r"|SIB\d+"
    r"|FR[12]"
    r"|(?:µ|mu)\s*=\s*\d+"
    r"|(?:5QI|QCI|SST)\s*[=:]?\s*\d+"
    r"|\d+(?:\.\d+)?\s*(?:kHz|MHz|GHz|ms|µs|us|s|min|dB|dBm|Gbit/s|Gbps|Mbps|Mbit/s|kbps|bits?|bytes?|octets?|slots?|symbols?|PRBs?|RBs?|nm|%)"
    r"|10\^-\d+"
    r"|Rel-\d{2}"
    r")\b",
    re.IGNORECASE,
)

# ASN.1 / camelCase / hyphenated IE identifiers (e.g. RRCSetupRequest, ue-Identity, establishmentCause)
IE_IDENTIFIER_RE = re.compile(
    r"\b("
    r"[A-Z][a-zA-Z0-9]*(?:Request|Response|Reject|Setup|Release|Reconfiguration|Complete|Failure|Message|Indication|Command|Confirm|Report|Config|Info|Identity|Timer|Container|Cause|State|Context|Bearer|Flow|Order|Item)"
    r"|[a-z]+(?:-[a-zA-Z0-9]+){1,4}"
    r"|[a-z]+[A-Z][a-zA-Z0-9]+"
    r")\b"
)

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "if", "in", "into", "is", "it", "its", "may", "might", "must", "not", "of",
    "on", "or", "shall", "should", "so", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "to", "under",
    "was", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "within", "would", "following", "statement", "true", "false",
    "according", "option", "correct", "incorrect", "select", "choose",
}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")


def normalize_spec_id(raw: str) -> str:
    """Normalize spec IDs like '3GPP TS 38.331' or 'TS38.331' -> 'TS 38.331'."""
    s = re.sub(r"\s+", " ", raw.strip().upper())
    s = re.sub(r"^3GPP\s+", "", s)
    s = re.sub(r"^ITU-T\s+", "", s)
    s = re.sub(r"^(T[SR])(\d{2}\.\d{3})$", r"\1 \2", s)
    s = re.sub(r"^TMF\s*(\d{3})$", r"TMF\1", s)
    s = re.sub(r"^RFC\s*(\d+)$", r"RFC \1", s)
    return s


def extract_spec_ids(text: str) -> List[str]:
    """Extract normalized telecom specification identifiers from text."""
    found: List[str] = []
    seen: Set[str] = set()
    for match in SPEC_ID_RE.finditer(text):
        norm = normalize_spec_id(match.group(1))
        if norm not in seen:
            seen.add(norm)
            found.append(norm)
    return found


def extract_clause_refs(text: str) -> List[str]:
    """Extract clause/section/table numbers such as '5.3.1' or '5.7.4-1'."""
    found: List[str] = []
    seen: Set[str] = set()
    for match in CLAUSE_REF_RE.finditer(text):
        val = match.group(1).upper()
        if val not in seen:
            seen.add(val)
            found.append(val)
    return found


def extract_numeric_tokens(text: str) -> List[str]:
    """Extract normalized technical numeric/timer/unit tokens (e.g. '30khz', 't300')."""
    found: List[str] = []
    seen: Set[str] = set()
    for match in NUMERIC_UNIT_RE.finditer(text):
        norm = re.sub(r"\s+", "", match.group(1).lower())
        norm = norm.replace("µ", "u")
        if norm not in seen:
            seen.add(norm)
            found.append(norm)
    return found


def extract_ie_identifiers(text: str) -> List[str]:
    """Extract ASN.1 / camelCase / hyphenated telecom Information Element names."""
    found: List[str] = []
    seen: Set[str] = set()
    for match in IE_IDENTIFIER_RE.finditer(text):
        raw = match.group(1)
        low = raw.lower()
        # Exclude plain stopwords or pure spec prefixes
        if len(low) < 4 or low in STOPWORDS:
            continue
        if low.startswith(("itu-t", "o-ran", "rel-", "non-")):
            continue
        if low not in seen:
            seen.add(low)
            found.append(raw)
    return found


def _split_camel_and_punct(token: str) -> List[str]:
    """Emit base token plus sub-tokens for camelCase or hyphenated identifiers."""
    out = [token.lower()]
    # Split camelCase (e.g. RRCSetupRequest -> rrc, setup, request)
    camel_parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|\d+", token)
    if len(camel_parts) > 1:
        for part in camel_parts:
            p = part.lower()
            if len(p) >= 2 and p not in STOPWORDS:
                out.append(p)
    # Split hyphen/slash/dot compound tokens (keeping original intact too)
    if any(ch in token for ch in ("-", "/", "_", ".")):
        for part in re.split(r"[-/_.]+", token):
            p = part.lower()
            if len(p) >= 2 and p not in STOPWORDS:
                out.append(p)
    return out


def tokenize_telecom(text: str, *, remove_stopwords: bool = True, split_compounds: bool = True) -> List[str]:
    """Domain-aware tokenizer that preserves spec numbers, timers, and IE names."""
    tokens: List[str] = []
    for match in _TOKEN_RE.finditer(text):
        raw = match.group(0)
        low = raw.lower()
        if remove_stopwords and low in STOPWORDS:
            continue
        if len(low) == 1 and not low.isdigit():
            continue
        if split_compounds:
            tokens.extend(_split_camel_and_punct(raw))
        else:
            tokens.append(low)
    return tokens


def expand_telecom_query(query: str, max_expansions: int = 10) -> Tuple[str, List[str]]:
    """Expand a telecom query bidirectionally using the 3GPP/ITU-T/TMF/O-RAN glossary.

    Matches longer compound acronyms (e.g. ``50G-PON``, ``NEAR-RT RIC``, ``S-NSSAI``)
    before shorter substrings so nested acronyms do not cross-trigger.

    Returns:
        (expanded_query_text, list_of_added_expansion_terms)
    """
    added: List[str] = []
    seen_added: Set[str] = set()
    q_upper = query.upper()
    q_lower = query.lower()
    matched_spans: List[Tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in matched_spans)

    # 1. Acronym -> Expansion (longest acronyms first, respecting hyphen boundaries)
    for acr in sorted(TELECOM_ACRONYMS.keys(), key=len, reverse=True):
        if len(added) >= max_expansions:
            break
        pattern = r"(?<![A-Za-z0-9-])" + re.escape(acr) + r"(?![A-Za-z0-9-])"
        m = re.search(pattern, q_upper)
        if m and not _overlaps(m.start(), m.end()):
            matched_spans.append((m.start(), m.end()))
            for phrase in TELECOM_ACRONYMS[acr][:2]:
                if len(added) >= max_expansions:
                    break
                if phrase.lower() not in q_lower and phrase.lower() not in seen_added:
                    added.append(phrase)
                    seen_added.add(phrase.lower())

    # 2. Expansion phrase -> Acronym
    for phrase, acrs in _REVERSE_EXPANSIONS.items():
        if len(added) >= max_expansions:
            break
        if phrase in q_lower:
            for acr in acrs:
                acr_pat = r"(?<![A-Za-z0-9-])" + re.escape(acr) + r"(?![A-Za-z0-9-])"
                if not re.search(acr_pat, q_upper) and acr.lower() not in seen_added:
                    added.append(acr)
                    seen_added.add(acr.lower())
                    break

    if not added:
        return query, []
    return f"{query} {' '.join(added)}", added
