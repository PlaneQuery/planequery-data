"""Operating carrier codes shared by the BTS reader and local flight audits."""

# BTS operating-carrier codes to their FAA/ICAO three-letter designators.
# Keep this explicit: the previously referenced OpenFlights data is stale for
# current regional carriers such as Envoy (MQ), PSA (OH), and Republic (YX).
# Source: https://www.aspm.faa.gov/aspmhelp/index/ASQP__Carrier_Codes_and_Names.html
BTS_CARRIER_ICAO_CODES = {
    "9E": "EDV",
    "AA": "AAL",
    "AS": "ASA",
    "AX": "LOF",
    "B6": "JBU",
    "C5": "UCA",
    "CP": "CPZ",
    "DL": "DAL",
    "EM": "CFS",
    "EV": "ASQ",
    "F9": "FFT",
    "G4": "AAY",
    "G7": "GJS",
    "HA": "HAL",
    "KS": "NLA",
    "MQ": "ENY",
    "NK": "NKS",
    "OH": "JIA",
    "OO": "SKW",
    "PT": "PDT",
    "QX": "QXE",
    "UA": "UAL",
    "WN": "SWA",
    "YV": "ASH",
    "YX": "RPA",
    "ZW": "AWI",
}
