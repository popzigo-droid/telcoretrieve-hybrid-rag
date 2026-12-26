"""Built-in Multi-Standard Telecom Mini-Benchmark (3GPP / ITU-T / O-RAN / TM Forum / CAMARA).

Includes realistic cross-generation & cross-release distractor specifications
(LTE TS 36.331 / TS 36.211 / TS 36.413 / TS 23.401 / TS 24.301, legacy XGS-PON
ITU-T G.9807.1, sibling TM Forum TMF620/TMF622 specs, and overview clauses)
so pure lexical BM25 faces authentic telecom retrieval ambiguities, while
Spec-Aware Chunking + Glossary Expansion + Hybrid RRF + Cross-Signal Reranking
demonstrates real measurable improvements.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from .chunker import TelecomChunk, chunk_corpus
from .generator import EvidenceGroundedGenerator
from .pipeline import EvaluationReport, QuestionItem, TelcoRetrievePipeline
from .retriever import BM25PlusIndex, HybridTelcoRetriever


def build_telecom_benchmark_corpus() -> List[Dict[str, Any]]:
    """Return 17 realistic multi-clause telecom specifications with sibling distractors."""
    return [
        # ---------------- 5G NR / 5GC SPECS ----------------
        {
            "doc_id": "3GPP_TS_38_331_Rel17",
            "spec_id": "TS 38.331",
            "release": "Rel-17",
            "text": """# 5.3.1 Introduction to RRC Connection Control
This clause defines general Radio Resource Control connection management procedures between the mobile terminal and Next Generation Radio Access Network base station. Signalling Radio Bearer SRB0 carries initial messages over the Common Control Channel before dedicated security is activated, whereas SRB1 carries dedicated control messages and piggybacked Non-Access Stratum payloads. Additional background notes discuss idle mode cell reselection, paging reception, and general state transitions across RRC_IDLE, RRC_INACTIVE, and RRC_CONNECTED states in 5G New Radio networks.

# 5.3.3 RRC connection establishment
The purpose of this procedure is to establish an RRC connection in New Radio. Upon initiating connection setup, the mobile terminal starts timer T300 and transmits the RRCSetupRequest message on SRB0. If timer T300 expires before receiving RRCSetup or RRCReject, the device resets MAC, releases the MAC configuration, and informs upper layers about the failure to establish the radio connection. Successful reception of RRCSetup transitions the terminal to RRC_CONNECTED and triggers RRCSetupComplete carrying the selected PLMN identity and dedicated NAS message.
```asn1
RRCSetupRequest-IEs ::= SEQUENCE {
    ue-Identity            InitialUE-Identity,
    establishmentCause     EstablishmentCause,
    spare                  BIT STRING (SIZE (1))
}
```

# 5.3.5 RRC reconfiguration
The network uses the RRCReconfiguration message on SRB1 to modify an established radio connection, including adding or releasing Data Radio Bearers, configuring measurement objects, applying secondary cell groups, and executing conditional handover. Upon applying the reconfiguration, the device replies with RRCReconfigurationComplete.

# 5.3.10 Radio link failure related actions
Upon detecting N310 consecutive out-of-sync indications from physical layer monitoring, the terminal starts timer T310. If T310 expires without receiving N311 consecutive in-sync indications, the device declares radio link failure and initiates connection re-establishment governed by timer T311.

# 7.1 Timers (Informative)
Table 7.1.1-1: New Radio RRC Protocol Timers
| Timer | Start Trigger | Stop Trigger | At Expiry |
| --- | --- | --- | --- |
| T300 | Transmission of RRCSetupRequest | Reception of RRCSetup or RRCReject | Reset MAC and inform upper layers |
| T301 | Transmission of RRCReestablishmentRequest | Reception of RRCReestablishment or RRCSetup | Go to RRC_IDLE |
| T310 | N310 consecutive out-of-sync indications | N311 consecutive in-sync indications | Declare radio link failure |
| T311 | Initiating RRC connection re-establishment | Selection of suitable NR or inter-RAT cell | Enter RRC_IDLE |
""",
        },
        {
            "doc_id": "3GPP_TS_38_211_Rel17",
            "spec_id": "TS 38.211",
            "release": "Rel-17",
            "text": """# 4.2 Numerologies
Multiple Orthogonal Frequency Division Multiplexing numerologies are supported in New Radio physical layer. Each numerology index mu determines the frequency separation between adjacent subcarriers as 15 kHz multiplied by 2 to the power of mu, and dictates slot duration for normal cyclic prefix. Normal cyclic prefix provides 14 OFDM symbols per slot, whereas extended cyclic prefix at mu = 2 provides 12 OFDM symbols per slot.

Table 4.2-1: Supported transmission numerologies
| mu | Subcarrier spacing | Cyclic prefix | Slots per 1 ms subframe |
| --- | --- | --- | --- |
| 0 | 15 kHz | Normal | 1 |
| 1 | 30 kHz | Normal | 2 |
| 2 | 60 kHz | Normal, Extended | 4 |
| 3 | 120 kHz | Normal | 8 |
| 4 | 240 kHz | Normal | 16 |

# 4.4.4 Resource blocks and bandwidth parts
A Physical Resource Block consists of 12 consecutive subcarriers in the frequency domain. A Bandwidth Part is a contiguous subset of common resource blocks defined for a given numerology on a given carrier. In Frequency Range 1 (sub-6 GHz), the maximum single carrier channel bandwidth is 100 MHz with up to 273 resource blocks at 30 kHz spacing, whereas Frequency Range 2 (millimeter wave) supports up to 400 MHz per carrier.

# 6.3.3 Physical random access channel
The Physical Random Access Channel carries random access preambles generated from Zadoff-Chu sequences during initial access and uplink timing synchronization.
""",
        },
        {
            "doc_id": "3GPP_TS_38_413_Rel17",
            "spec_id": "TS 38.413",
            "release": "Rel-17",
            "text": """# 8.2.1 PDU Session Resource Setup
The purpose of the Protocol Data Unit Session Resource Setup procedure is to assign resources on Uu and NG-U interfaces for one or more sessions. The Access and Mobility Management Function initiates the procedure by sending the PDUSessionResourceSetupRequest message to the NG-RAN node containing the NAS-PDU and QoS Flow Setup Request List.

# 8.6.1 Initial UE Message
When an Next Generation Radio Access Network node receives the first Non-Access Stratum message from a mobile device over the radio interface, it sends the NG Application Protocol InitialUEMessage to the Access and Mobility Management Function. This signalling message establishes the UE-associated logical NG connection and carries RAN-UE-NGAP-ID, NAS-PDU, UserLocationInformation, and RRCEstablishmentCause.

# 9.3.1.2 NGAP Cause Values
Cause categories in NG Application Protocol are divided into Radio Network Layer, Transport Layer, NAS, Protocol, and Miscellaneous cause groups.
""",
        },
        {
            "doc_id": "3GPP_TS_23_501_Rel17",
            "spec_id": "TS 23.501",
            "release": "Rel-17",
            "text": """# 5.15.2 Network Slicing Identification
A network slice in the 5G Core Network is uniquely identified by Single Network Slice Selection Assistance Information, consisting of an 8-bit Slice Service Type mandatory field and an optional 24-bit Slice Differentiator used to distinguish multiple slices of the same service type. Standard Slice Service Type values are 1 for enhanced Mobile Broadband, 2 for Ultra-Reliable Low Latency Communications, 3 for Massive IoT, and 4 for V2X.

# 5.7.4 Standardized Quality of Service characteristics mapping
Each 5G Quality of Service Flow is referenced by a 5G QoS Identifier pointing to standardized forwarding behavior at the User Plane Function and radio access node. Non-standardized dynamic profiles may also be signalled dynamically via the Policy Control Function during session modification.

Table 5.7.4-1: Standardized 5G QoS Identifier characteristics
| 5QI | Resource Type | Default Priority Level | Packet Delay Budget | Packet Error Rate | Example Services |
| --- | --- | --- | --- | --- | --- |
| 1 | GBR | 20 | 100 ms | 10^-2 | Conversational Voice |
| 2 | GBR | 40 | 150 ms | 10^-3 | Conversational Video |
| 5 | Non-GBR | 10 | 100 ms | 10^-6 | IMS Signalling |
| 9 | Non-GBR | 90 | 300 ms | 10^-6 | Buffered video and TCP traffic |
| 82 | Delay Critical GBR | 19 | 10 ms | 10^-4 | Discrete Automation |

# 6.2.2 Access and Mobility Management Function
The Access and Mobility Management Function terminates the N1 Non-Access Stratum interface and N2 control plane interface, handles registration management, reachability management, and mobility management without managing user plane session routing.
""",
        },
        {
            "doc_id": "3GPP_TS_24_501_Rel17",
            "spec_id": "TS 24.501",
            "release": "Rel-17",
            "text": """# 5.5.1.2 Registration procedure for initial registration
During initial network registration over Non-Access Stratum signalling, the terminal transmits a REGISTRATION REQUEST containing either a 5G Globally Unique Temporary Identifier or a Subscription Concealed Identifier so that the permanent subscriber identity is never transmitted in cleartext over the air interface. Upon transmission, the mobile starts timer T3510 and awaits network authentication and security mode control.

# 10.2 Timers of 5GS mobility management
Table 10.2.1: NAS Mobility Management Timers
| Timer | Default Value | Start Condition | Stop Condition |
| --- | --- | --- | --- |
| T3510 | 15 s | REGISTRATION REQUEST sent | REGISTRATION ACCEPT or REJECT received |
| T3511 | 10 s | Registration failure retry backoff | Expiry triggers re-attempt |
| T3512 | 54 min | Periodic registration timer in 5GMM-IDLE | Entering 5GMM-CONNECTED |
""",
        },
        {
            "doc_id": "3GPP_TS_38_321_Rel17",
            "spec_id": "TS 38.321",
            "release": "Rel-17",
            "text": """# 5.7 Discontinuous Reception
Medium Access Control layer Discontinuous Reception allows the terminal to save battery power by monitoring the Physical Downlink Control Channel only during configured Active Time windows. The drx-onDurationTimer specifies the initial wake duration at the start of a cycle, while drx-InactivityTimer extends monitoring after receiving a new downlink or uplink transmission grant.

# 5.4.2 Hybrid Automatic Repeat Request Entity
Each serving cell has one Hybrid Automatic Repeat Request entity maintaining parallel stop-and-wait processes with soft combining. In New Radio, up to 16 parallel downlink processes per serving cell are supported by default, extendable to 32 processes for non-terrestrial networks.
""",
        },
        # ---------------- ITU-T / O-RAN / TM FORUM / CAMARA SPECS ----------------
        {
            "doc_id": "ITU_T_G_9804_1",
            "spec_id": "G.9804.1",
            "release": "2021",
            "text": """# 7.2 Higher Speed Passive Optical Network Line Rates
Recommendation ITU-T G.9804.1 defines the general requirements for Higher Speed Passive Optical Network systems operating over a single optical distribution network wavelength pair between the Optical Line Terminal and Optical Network Units. The nominal downstream line rate is 49.7664 Gbit/s, paired with selectable upstream line rates of 12.4416 Gbit/s, 24.8832 Gbit/s, or 49.7664 Gbit/s. Forward error correction based on LDPC coding is mandatory in both transmission directions.

# 8.1 Wavelength Plan and Coexistence
To ensure coexistence with legacy GPON and XGS-PON deployments on the same fiber plant, the 50 Gigabit-capable Passive Optical Network places its downstream optical band in the O-band around 1340 nm to 1344 nm, while the upstream wavelength band occupies 1260 nm to 1280 nm (reduced option 1290 nm to 1310 nm).
""",
        },
        {
            "doc_id": "ITU_T_Y_3172",
            "spec_id": "Y.3172",
            "release": "2019",
            "text": """# 7.1 Architectural Framework for Machine Learning in Future Networks
Recommendation ITU-T Y.3172 specifies an architectural framework for integrating machine learning pipelines into IMT-2020 and future networks. The Machine Learning Sandbox provides an isolated training and validation environment decoupled from live production network functions so candidate models can be verified before deployment into the live ML pipeline.

# 8.2 ML Function Orchestrator
The Machine Learning Function Orchestrator manages lifecycle operations including node selection, chaining of data collection nodes, model training nodes, and inference sinks across underlay network domains.
""",
        },
        {
            "doc_id": "ORAN_WG3_E2AP",
            "spec_id": "O-RAN.WG3.E2AP",
            "release": "v03.00",
            "text": """# 4.2 Near-Real-Time Control Loop and E2 Interface
The Open Radio Access Network architecture introduces the Near-Real-Time RAN Intelligent Controller operating closed-loop radio resource optimization on control loop timescales between 10 ms and 1 second. It connects to E2 nodes (Central Unit and Distributed Unit) over the E2 Application Protocol interface using pluggable E2 Service Models such as E2SM-KPM for key performance measurement reporting and E2SM-RC for RAN control actions.

# 4.3 Non-Real-Time RIC and A1 Interface
By contrast, the Non-Real-Time RAN Intelligent Controller resides within the Service Management and Orchestration framework and handles policy guidance, enrichment information, and ML model training on control loops strictly greater than 1 second via the A1 interface.
""",
        },
        {
            "doc_id": "TMF_641",
            "spec_id": "TMF641",
            "release": "v4.1.0",
            "text": """# 4.1 Service Ordering Management Open API
TM Forum Open API TMF641 provides a standardized REST interface for creating, querying, modifying, and cancelling customer-facing or resource-facing service orders. The primary resource endpoint is /serviceOrder, and each order contains one or more serviceOrderItem entries transitioning through lifecycle states including acknowledged, inProgress, completed, failed, or cancelled.

# 4.2 Service Order Notifications
Event subscriptions via POST /hub deliver ServiceOrderCreateEvent and ServiceOrderStateChangeEvent callbacks to upstream orchestration platforms.
""",
        },
        {
            "doc_id": "CAMARA_QOD_API",
            "spec_id": "CAMARA-QoD",
            "release": "v1.0.0",
            "text": """# 3.1 Quality on Demand Network API
The GSMA CAMARA Quality on Demand network API allows external application servers to request deterministic low-latency or high-throughput network sessions for a specific mobile device via the Network Exposure Function and Policy Control Function. Clients create a bounded-duration session using POST /sessions specifying qosProfile, device identifier, applicationServer IP, and duration in seconds (maximum default session duration 86400 seconds).
""",
        },
        # ---------------- REALISTIC SIBLING / LEGACY DISTRACTOR SPECS ----------------
        {
            "doc_id": "3GPP_TS_36_331_Rel17_LTE",
            "spec_id": "TS 36.331",
            "release": "Rel-17",
            "text": """# 5.3.3 RRC connection establishment (E-UTRA LTE)
In Evolved Universal Terrestrial Radio Access (LTE), the UE initiates RRC connection establishment by sending RRCConnectionRequest on SRB0 and starting timer T300. This legacy LTE procedure uses establishmentCause and ue-Identity inside RRCConnectionRequest-r8-IEs, and upon expiry of T300 resets MAC and notifies upper layers. For radio link failure in LTE, the UE detects N310 consecutive out-of-sync indications from Layer 1, starts timer T310, and declares RLF if T310 expires before N311 in-sync indications.

# 5.3.5 RRC connection reconfiguration (E-UTRA LTE)
In LTE, RRCConnectionReconfiguration is transmitted on SRB1 to modify radio bearers, measurement configurations, and mobility control information, followed by RRCConnectionReconfigurationComplete.
""",
        },
        {
            "doc_id": "3GPP_TS_36_211_Rel17_LTE",
            "spec_id": "TS 36.211",
            "release": "Rel-17",
            "text": """# 6.2.3 Resource blocks (E-UTRA LTE)
In LTE physical layer, a Physical Resource Block (PRB) spans 12 consecutive subcarriers with fixed 15 kHz subcarrier spacing (SCS) in standard unicast transmissions. A single LTE component carrier supports channel bandwidths up to 20 MHz corresponding to 100 PRBs, without flexible multiple numerologies or Bandwidth Parts.
""",
        },
        {
            "doc_id": "3GPP_TS_36_413_Rel17_LTE",
            "spec_id": "TS 36.413",
            "release": "Rel-17",
            "text": """# 8.6.2.1 Initial UE Message (S1AP LTE)
When an eNB receives the first NAS message over the LTE air interface, it transmits the S1 Application Protocol InitialUEMessage to the Mobility Management Entity (MME), carrying eNB-UE-S1AP-ID, NAS-PDU, TAI, E-UTRAN-CGI, and RRC-Establishment-Cause.
""",
        },
        {
            "doc_id": "3GPP_TS_23_401_Rel17_LTE",
            "spec_id": "TS 23.401",
            "release": "Rel-17",
            "text": """# 4.7.2.1 Standardized QCI characteristics (EPS LTE)
In Evolved Packet System (EPS), bearer forwarding treatment is controlled by QoS Class Identifier (QCI). QCI 1 is GBR with priority 2 and 100 ms Packet Delay Budget for Conversational Voice, QCI 5 is Non-GBR with priority 1 and 100 ms PDB for IMS Signalling, and QCI 9 is Non-GBR with 300 ms PDB for default TCP traffic. Network slicing via S-NSSAI is not defined in legacy EPS core.
""",
        },
        {
            "doc_id": "3GPP_TS_24_301_Rel17_LTE",
            "spec_id": "TS 24.301",
            "release": "Rel-17",
            "text": """# 5.5.1.2.2 Attach procedure initiation (EPS NAS)
During initial EPS NAS attach, the UE transmits an ATTACH REQUEST carrying either an EPS GUTI or IMSI in cleartext (before 5G concealment) and starts timer T3410 (default 15 s). Periodic tracking area update timer T3412 has a default value of 54 min in EMM-IDLE state.
""",
        },
        {
            "doc_id": "ITU_T_G_9807_1_XGSPON",
            "spec_id": "G.9807.1",
            "release": "2016",
            "text": """# 7.1 10-Gigabit-capable Symmetric Passive Optical Network (XGS-PON)
Recommendation ITU-T G.9807.1 defines XGS-PON operating between OLT and ONU at symmetric 9.95328 Gbit/s downstream and upstream line rates, using 1577 nm downstream wavelength and 1270 nm upstream wavelength to coexist with GPON on the same fiber plant.
""",
        },
        {
            "doc_id": "TMF_620_622_CATALOG_ORDER",
            "spec_id": "TMF622",
            "release": "v4.0.0",
            "text": """# 4.1 Product Ordering Management Open API (TMF622)
TM Forum Open API TMF622 exposes the /productOrder REST endpoint with productOrderItem entries for commercial customer order capture, transitioning through acknowledged, inProgress, completed, failed, and cancelled states. Companion API TMF620 manages Product Catalog Management offerings via /productOffering.
""",
        },
        {
            "doc_id": "3GPP_TS_36_321_Rel17_LTE",
            "spec_id": "TS 36.321",
            "release": "Rel-17",
            "text": """# 5.4.2 HARQ Entity (E-UTRA LTE MAC)
In LTE MAC layer operation, there is one DL HARQ entity per serving cell maintaining 8 parallel stop-and-wait DL HARQ processes by default for FDD carriers, with soft combining in the physical layer.

# 5.7 Discontinuous Reception (DRX in LTE MAC)
In E-UTRA MAC DRX operation, onDurationTimer controls initial PDCCH wake monitoring and drx-InactivityTimer extends active time after receiving a PDCCH grant.
""",
        },
        {
            "doc_id": "ORAN_WG2_A1_GAP",
            "spec_id": "O-RAN.WG2.A1AP",
            "release": "v04.00",
            "text": """# 4.1 A1 Interface Policy Guidance and Near-RT RIC Interaction
The A1 interface connects the Non-RT RIC in SMO to the Near-RT RIC to deliver A1 policy statements and enrichment information for RAN optimization over control loop timescales exceeding 1 second, while real-time E2AP actuation toward CU and DU nodes remains inside the Near-RT RIC.
""",
        },
    ]


def build_telecom_benchmark_questions() -> List[QuestionItem]:
    """24 realistic telecom questions (16 MCQ + 8 TRUE/FALSE) with acronym & cross-spec challenges."""
    return [
        # 1. Acronym + Timer lookup (5G TS 38.331 vs LTE TS 36.331 distractor)
        QuestionItem(
            question_id="TELCO_01",
            question="Which timer is started by the UE immediately upon transmitting RRCSetupRequest on SRB0 during RRC connection establishment in TS 38.331?",
            question_type="mcq",
            options={"A": "T300", "B": "T310", "C": "T3510", "D": "T311"},
            gold_answer="A",
            relevant_spec_ids=["TS 38.331"],
            relevant_clauses=["5.3.3", "7.1"],
        ),
        # 2. ASN.1 IE fields lookup
        QuestionItem(
            question_id="TELCO_02",
            question="In TS 38.331 § 5.3.3, which mandatory IE inside RRCSetupRequest-IEs indicates the reason for initiating the RRC connection?",
            question_type="mcq",
            options={"A": "drx-InactivityTimer", "B": "establishmentCause", "C": "serviceOrderItem", "D": "qosProfile"},
            gold_answer="B",
            relevant_spec_ids=["TS 38.331"],
            relevant_clauses=["5.3.3"],
        ),
        # 3. Pure acronym gap (RLF / L1 in 5G NR vs LTE TS 36.331 distractor)
        QuestionItem(
            question_id="TELCO_03",
            question="In 5G NR RRC, what event triggers timer T310 prior to declaring RLF?",
            question_type="mcq",
            options={
                "A": "Transmission of RRCReconfigurationComplete on SRB1",
                "B": "N310 consecutive out-of-sync indications from physical layer monitoring",
                "C": "Reception of REGISTRATION REJECT from AMF",
                "D": "Expiry of drx-onDurationTimer at MAC layer",
            },
            gold_answer="B",
            relevant_spec_ids=["TS 38.331"],
            relevant_clauses=["5.3.10", "7.1"],
        ),
        # 4. Table numeric lookup with acronym (SCS & slots for mu=2)
        QuestionItem(
            question_id="TELCO_04",
            question="For 5G NR OFDM numerology mu = 2, what is the SCS and number of slots per 1 ms subframe?",
            question_type="mcq",
            options={
                "A": "15 kHz and 1 slot",
                "B": "30 kHz and 2 slots",
                "C": "60 kHz and 4 slots",
                "D": "120 kHz and 8 slots",
            },
            gold_answer="C",
            relevant_spec_ids=["TS 38.211"],
            relevant_clauses=["4.2"],
        ),
        # 5. Pure acronym expansion gap (PRB / FR1 / BWP — LTE TS 36.211 has verbatim PRB/SCS!)
        QuestionItem(
            question_id="TELCO_05",
            question="For NR BWP operation in FR1, how many subcarriers form one PRB and what is the maximum single carrier bandwidth?",
            question_type="mcq",
            options={
                "A": "12 subcarriers and 100 MHz",
                "B": "24 subcarriers and 400 MHz",
                "C": "12 subcarriers and 20 MHz",
                "D": "6 subcarriers and 20 MHz",
            },
            gold_answer="A",
            relevant_spec_ids=["TS 38.211"],
            relevant_clauses=["4.4.4"],
        ),
        # 6. Acronym-heavy NGAP vs S1AP distractor (TS 38.413 spells out NG Application Protocol & AMF)
        QuestionItem(
            question_id="TELCO_06",
            question="Which NGAP message does an NG-RAN node send to the AMF to transfer the first NAS payload and establish the logical NG connection?",
            question_type="mcq",
            options={
                "A": "RRCSetupRequest",
                "B": "PDUSessionResourceSetupRequest",
                "C": "InitialUEMessage",
                "D": "RRCReconfiguration",
            },
            gold_answer="C",
            relevant_spec_ids=["TS 38.413"],
            relevant_clauses=["8.6.1"],
        ),
        # 7. Pure acronym-to-expansion gap: 5GC S-NSSAI / SST / SD (LTE TS 23.401 actually mentions S-NSSAI verbatim!)
        QuestionItem(
            question_id="TELCO_07",
            question="In 5GC network slicing, what are the field bit lengths of SST and SD inside an S-NSSAI?",
            question_type="mcq",
            options={
                "A": "16-bit SST and 16-bit SD",
                "B": "8-bit SST and 24-bit SD",
                "C": "24-bit SST and 8-bit SD",
                "D": "8-bit SST and 8-bit SD",
            },
            gold_answer="B",
            relevant_spec_ids=["TS 23.501"],
            relevant_clauses=["5.15.2"],
        ),
        # 8. Standardized 5QI table lookup (PDB & Resource Type for 5QI 82)
        QuestionItem(
            question_id="TELCO_08",
            question="According to TS 23.501 Table 5.7.4-1, what are the PDB and Resource Type for standardized 5QI 82?",
            question_type="mcq",
            options={
                "A": "100 ms and GBR",
                "B": "300 ms and Non-GBR",
                "C": "10 ms and Delay Critical GBR",
                "D": "150 ms and GBR",
            },
            gold_answer="C",
            relevant_spec_ids=["TS 23.501"],
            relevant_clauses=["5.7.4"],
        ),
        # 9. 5QI vs QCI distractor (TS 23.501 vs TS 23.401)
        QuestionItem(
            question_id="TELCO_09",
            question="In TS 23.501 Table 5.7.4-1, which example service maps to 5QI 1 with Default Priority Level 20 and PDB 100 ms?",
            question_type="mcq",
            options={
                "A": "IMS Signalling",
                "B": "Conversational Voice",
                "C": "Discrete Automation",
                "D": "Buffered video and TCP traffic",
            },
            gold_answer="B",
            relevant_spec_ids=["TS 23.501"],
            relevant_clauses=["5.7.4"],
        ),
        # 10. Acronym-to-expansion gap: SUCI / 5G-GUTI / NAS registration vs EPS TS 24.301 distractor
        QuestionItem(
            question_id="TELCO_10",
            question="During 5GS initial NAS registration using SUCI or 5G-GUTI instead of cleartext SUPI, which timer default value applies to T3510?",
            question_type="mcq",
            options={
                "A": "15 s",
                "B": "54 min",
                "C": "10 s",
                "D": "100 ms",
            },
            gold_answer="A",
            relevant_spec_ids=["TS 24.501"],
            relevant_clauses=["5.5.1.2", "10.2"],
        ),
        # 11. Acronym-to-expansion gap: HARQ in 5G NR MAC (TS 38.321 spells out Hybrid Automatic Repeat Request!)
        QuestionItem(
            question_id="TELCO_11",
            question="In NR MAC layer operation, how many parallel DL HARQ processes per serving cell are supported by default?",
            question_type="mcq",
            options={"A": "4", "B": "8", "C": "16", "D": "64"},
            gold_answer="C",
            relevant_spec_ids=["TS 38.321"],
            relevant_clauses=["5.4.2"],
        ),
        # 12. Acronym-to-expansion gap: 50G-PON / OLT / ONU (G.9807.1 has OLT/ONU verbatim, G.9804.1 spells them out!)
        QuestionItem(
            question_id="TELCO_12",
            question="For 50G-PON systems between OLT and ONU, what is the nominal DL line rate?",
            question_type="mcq",
            options={
                "A": "12.4416 Gbit/s",
                "B": "24.8832 Gbit/s",
                "C": "49.7664 Gbit/s",
                "D": "9.95328 Gbit/s",
            },
            gold_answer="C",
            relevant_spec_ids=["G.9804.1"],
            relevant_clauses=["7.2"],
        ),
        # 13. ITU-T G.9804.1 O-band wavelength coexistence vs XGS-PON G.9807.1 distractor
        QuestionItem(
            question_id="TELCO_13",
            question="Which downstream optical wavelength band is designated for 50G-PON to coexist with GPON and XGS-PON?",
            question_type="mcq",
            options={
                "A": "1260 nm to 1280 nm",
                "B": "1340 nm to 1344 nm",
                "C": "1577 nm",
                "D": "1270 nm",
            },
            gold_answer="B",
            relevant_spec_ids=["G.9804.1"],
            relevant_clauses=["8.1"],
        ),
        # 14. Acronym-to-expansion gap: Near-RT RIC / E2AP / CU / DU
        QuestionItem(
            question_id="TELCO_14",
            question="What closed-loop control timescale does the Near-RT RIC operate over with CU and DU nodes via E2AP in O-RAN?",
            question_type="mcq",
            options={
                "A": "Strictly less than 1 ms",
                "B": "Between 10 ms and 1 second",
                "C": "Strictly greater than 1 second",
                "D": "Between 10 minutes and 1 hour",
            },
            gold_answer="B",
            relevant_spec_ids=["O-RAN.WG3.E2AP"],
            relevant_clauses=["4.2"],
        ),
        # 15. TM Forum Open APIs disambiguation (TMF641 vs TMF622 distractor)
        QuestionItem(
            question_id="TELCO_15",
            question="Which TM Forum Open API exposes the /serviceOrder REST resource with serviceOrderItem entries for service order management?",
            question_type="mcq",
            options={"A": "TMF620", "B": "TMF622", "C": "TMF641", "D": "TMF642"},
            gold_answer="C",
            relevant_spec_ids=["TMF641"],
            relevant_clauses=["4.1"],
        ),
        # 16. Acronym-to-expansion gap: CAMARA QoD / NEF / PCF
        QuestionItem(
            question_id="TELCO_16",
            question="In the CAMARA QoD API integrated with NEF and PCF, which HTTP operation creates a session and what is its maximum default duration?",
            question_type="mcq",
            options={
                "A": "POST /sessions with maximum default duration 86400 seconds",
                "B": "POST /hub with maximum default duration 3600 seconds",
                "C": "GET /sessions with maximum default duration 100 ms",
                "D": "DELETE /qosProfile with maximum default duration 54 min",
            },
            gold_answer="A",
            relevant_spec_ids=["CAMARA-QoD"],
            relevant_clauses=["3.1"],
        ),
        # --- 8 TRUE/FALSE QUESTIONS ---
        QuestionItem(
            question_id="TELCO_17",
            question="In TS 38.331, the RRCReconfiguration message is carried on SRB1 to modify an established radio connection and configure Data Radio Bearers.",
            question_type="tf",
            gold_answer="TRUE",
            relevant_spec_ids=["TS 38.331"],
            relevant_clauses=["5.3.5"],
        ),
        QuestionItem(
            question_id="TELCO_18",
            question="In TS 38.211 Table 4.2-1, numerology mu = 1 uses 15 kHz subcarrier spacing and 8 slots per subframe.",
            question_type="tf",
            gold_answer="FALSE",
            relevant_spec_ids=["TS 38.211"],
            relevant_clauses=["4.2"],
        ),
        # 19. Acronym-to-expansion gap: SST / URLLC without spec ID
        QuestionItem(
            question_id="TELCO_19",
            question="In 5GC network slicing, SST value 2 corresponds to URLLC.",
            question_type="tf",
            gold_answer="TRUE",
            relevant_spec_ids=["TS 23.501"],
            relevant_clauses=["5.15.2"],
        ),
        QuestionItem(
            question_id="TELCO_20",
            question="In TS 24.501 Table 10.2.1, the periodic registration timer T3512 has a default value of 15 s.",
            question_type="tf",
            gold_answer="FALSE",
            relevant_spec_ids=["TS 24.501"],
            relevant_clauses=["10.2"],
        ),
        QuestionItem(
            question_id="TELCO_21",
            question="In TS 38.321 § 5.7 DRX operation, drx-InactivityTimer extends monitoring after receiving a new downlink or uplink transmission grant.",
            question_type="tf",
            gold_answer="TRUE",
            relevant_spec_ids=["TS 38.321"],
            relevant_clauses=["5.7"],
        ),
        QuestionItem(
            question_id="TELCO_22",
            question="Recommendation ITU-T Y.3172 defines a Machine Learning Sandbox to train and validate candidate models decoupled from live production network functions.",
            question_type="tf",
            gold_answer="TRUE",
            relevant_spec_ids=["Y.3172"],
            relevant_clauses=["7.1"],
        ),
        QuestionItem(
            question_id="TELCO_23",
            question="In O-RAN architecture, the Non-RT RIC operates on closed-loop timescales between 10 ms and 1 second over the E2 interface.",
            question_type="tf",
            gold_answer="FALSE",
            relevant_spec_ids=["O-RAN.WG3.E2AP"],
            relevant_clauses=["4.2", "4.3"],
        ),
        QuestionItem(
            question_id="TELCO_24",
            question="In TS 23.501 § 5.7.4, standardized 5QI 5 is a Non-GBR flow with Default Priority Level 10 used for IMS Signalling.",
            question_type="tf",
            gold_answer="TRUE",
            relevant_spec_ids=["TS 23.501"],
            relevant_clauses=["5.7.4"],
        ),
    ]


def run_benchmark(context_budget: int = 210) -> Dict[str, Any]:
    """Execute real side-by-side benchmark across retrieval stages and compression."""
    docs = build_telecom_benchmark_corpus()
    chunks: List[TelecomChunk] = chunk_corpus(docs, max_tokens=220, overlap_tokens=30)
    questions = build_telecom_benchmark_questions()

    reports: Dict[str, EvaluationReport] = {}

    # 1. Pure Raw BM25 Baseline (no glossary expansion, no field weights, uncompressed top-3)
    raw_retriever = HybridTelcoRetriever(use_glossary_expansion=False)
    raw_retriever.bm25 = BM25PlusIndex(use_glossary_expansion=False, use_field_weighting=False)
    raw_retriever.index(chunks)
    raw_pipe = TelcoRetrievePipeline(
        retriever=raw_retriever,
        generator=EvidenceGroundedGenerator(),
        top_k=5,
        context_chunks=3,
        compress_context=False,
    )
    _, rep_raw_bm25 = raw_pipe.run(questions, retrieval_mode="bm25_only")
    rep_raw_bm25.mode = "pure_bm25_baseline"
    reports["pure_bm25_baseline"] = rep_raw_bm25

    # 2-4. Full HybridTelcoRetriever modes with Token-Budgeted Compression
    full_retriever = HybridTelcoRetriever(use_glossary_expansion=True).index(chunks)
    for mode in ("dense_only", "hybrid_rrf", "hybrid_rerank"):
        pipe = TelcoRetrievePipeline(
            retriever=full_retriever,
            generator=EvidenceGroundedGenerator(),
            top_k=5,
            context_chunks=3,
            context_token_budget=context_budget,
            compress_context=True,
        )
        _, rep = pipe.run(questions, retrieval_mode=mode)
        reports[mode] = rep

    base = reports["pure_bm25_baseline"]
    best = reports["hybrid_rerank"]
    deltas = {
        "delta_recall_at_1": round(best.recall_at_1 - base.recall_at_1, 4),
        "delta_recall_at_3": round(best.recall_at_3 - base.recall_at_3, 4),
        "delta_recall_at_5": round(best.recall_at_5 - base.recall_at_5, 4),
        "delta_mrr": round(best.mrr - base.mrr, 4),
        "delta_ndcg_at_5": round(best.ndcg_at_5 - base.ndcg_at_5, 4),
        "delta_accuracy": round(best.accuracy - base.accuracy, 4),
        "prompt_token_reduction_pct": round(
            100.0 * (base.avg_prompt_tokens - best.avg_prompt_tokens) / max(1.0, base.avg_prompt_tokens),
            2,
        ),
        "delta_zindi_composite": round(best.zindi_composite_score - base.zindi_composite_score, 4),
    }

    return {
        "num_documents": len(docs),
        "num_chunks": len(chunks),
        "num_questions": len(questions),
        "reports": {k: v.to_dict() for k, v in reports.items()},
        "deltas_hybrid_rerank_vs_pure_bm25": deltas,
    }


def _format_table(summary: Dict[str, Any]) -> str:
    lines = [
        f"TelcoRetrieve Built-in Mini-Benchmark ({summary['num_documents']} specs, "
        f"{summary['num_chunks']} chunks, {summary['num_questions']} questions)",
        "",
        "| Mode | R@1 | R@3 | R@5 | MRR | NDCG@5 | Acc | AvgTok | TokEff | Zindi(0.7/0.3) | Lat(ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, r in summary["reports"].items():
        lines.append(
            f"| {mode} | {r['recall_at_1']:.4f} | {r['recall_at_3']:.4f} | {r['recall_at_5']:.4f} | "
            f"{r['mrr']:.4f} | {r['ndcg_at_5']:.4f} | {r['accuracy']:.4f} | "
            f"{r['avg_prompt_tokens']:.1f} | {r['token_efficiency_proxy']:.4f} | "
            f"{r['zindi_composite_score']:.4f} | {r['avg_latency_ms']:.2f} |"
        )
    d = summary["deltas_hybrid_rerank_vs_pure_bm25"]
    lines.extend(
        [
            "",
            "Hybrid+Rerank vs Pure BM25 Baseline:",
            f"  dR@1={d['delta_recall_at_1']:+.4f}, dR@3={d['delta_recall_at_3']:+.4f}, "
            f"dR@5={d['delta_recall_at_5']:+.4f}, dMRR={d['delta_mrr']:+.4f}, "
            f"dNDCG@5={d['delta_ndcg_at_5']:+.4f}, dAcc={d['delta_accuracy']:+.4f}, "
            f"TokenReduction={d['prompt_token_reduction_pct']:+.2f}%, "
            f"dZindiComposite={d['delta_zindi_composite']:+.4f}",
        ]
    )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run built-in TelcoRetrieve Telecom Mini-Benchmark")
    parser.add_argument("--json", action="store_true", help="Output raw JSON metrics")
    parser.add_argument("--context-budget", type=int, default=210)
    args = parser.parse_args(argv)

    summary = run_benchmark(context_budget=args.context_budget)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(_format_table(summary))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
