# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Assemble observations without merging reports made with different definitions or datums."""

from pathlib import Path
import json
import re
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import ORIGIN, ROOT, RES

IOC = "https://doi.org/10.14284/482"
NCEI = "https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups?tsunamiEventId=6173"
PH = "https://tsunami.phivolcs.dost.gov.ph/Tsunami_Information/2026_Tsunami_Information/Jun/07/20260607_2337z_Advisory2_2.pdf"
FIELD = "https://sites.google.com/phivolcs.dost.gov.ph/offshore-sarangani-earthquake/home"
NAMRIA = "https://www.un.org/globalgeospatial/sites/default/files/2026-07/gi-enabler-for-resilience-transformation-sarangani-earthquake2.pdf#page=12"
BMKG = "https://rtsp.bmkg.go.id/publicdetail.php?eventid=20260608"
PTWC = "https://www.tsunami.gov/events/PHEB/2026/06/07/26158002/{}/WEPA40/WEPA40.txt"


def utc(minute):
    if pd.notna(minute):
        return (ORIGIN + pd.Timedelta(seconds=round(60 * minute))).isoformat()


def catalogue_time(item, prefix):
    if item.get(prefix + "Hour") is not None:
        return f"2026-06-{item[prefix + 'Day']:02}T{item[prefix + 'Hour']:02}:{item.get(prefix + 'Min', 0):02}:00"


def main():
    rows = []
    stations = pd.read_csv(RES / "stations.csv").set_index("code")
    picks = pd.read_csv(RES / "picks.csv")
    inv = pd.read_csv(RES / "sensor_inventory.csv").set_index(["code", "sensor"])
    for code, group in picks.groupby("code", sort=False):
        station = stations.loc[code] if code in stations.index else None
        site = dict(
            station=station["name"] if station is not None else "DART " + code,
            code=code,
            lat=station.latitude
            if station is not None
            else (12.992 if code == "52405" else stations.loc["dryu", "latitude"]),
            lon=station.longitude
            if station is not None
            else (132.232 if code == "52405" else stations.loc["dryu", "longitude"]),
            coordinate_basis="station metadata",
        )
        waters = (
            group[
                group.apply(
                    lambda x: (
                        (x.code, x.sensor) in inv.index
                        and inv.loc[(x.code, x.sensor), "kind"] == "sea level"
                    ),
                    axis=1,
                )
            ]
            if station is not None
            else group
        )
        if waters.empty:
            note = (
                "No water-level data resolved in the queried IOC window."
                if code not in ("dgum", "dgum2")
                else "IOC mirror of 52405. See the independent NDBC observation."
            )
            if code.startswith("dryu"):
                note = (
                    "IOC mirror of NDBC 21420. See the candidate packet in the independent US archive."
                )
            if code.startswith("djve"):
                note = (
                    "IOC mirror of 56003. No comparable long-period excess. Short waves undersampled."
                )
            rows.append(
                dict(
                    **site,
                    agency="IOC",
                    quantity="station search",
                    grade="U",
                    note=note,
                    source=IOC,
                )
            )
            continue
        for r in waters.itertuples():
            dart = code in ("52405", "21420")
            observed = r.grade != "U" or (code in ("abur", "pagb") and r.sensor in ("noaa1", "rad"))
            row = dict(
                **site,
                agency=r.provider,
                sensor=r.sensor,
                quantity="measured detided extrema" if observed else "first motion unresolved",
                datum="local fitted tide",
                grade=r.grade,
                source=IOC,
                note=r.interpretation,
            )
            if dart:
                row["source"] = "https://www.ndbc.noaa.gov/station_page.php?station=" + code
            if r.provider == "NOAA CO-OPS":
                row["source"] = "https://tidesandcurrents.noaa.gov/stationhome.html?id=1631428"
            if observed:
                row.update(
                    onset_earliest_min=r.arrival_earliest_min,
                    onset_latest_min=r.arrival_latest_min,
                    first_polarity=r.first_polarity,
                    resolved_lobe_polarity="positive" if dart else r.resolved_lobe_polarity,
                    first_lobe_m=r.first_extremum_m,
                    first_lobe_time_utc=utc(r.first_extremum_min),
                    first_amplitude_unc_m=r.first_amplitude_unc_m,
                    crest_m=r.burst_crest_m if dart else r.crest_12h_m,
                    trough_m=r.burst_trough_m if dart else r.trough_12h_m,
                    crest_utc=utc(r.burst_crest_min if dart else r.crest_12h_min),
                    trough_utc=utc(r.burst_trough_min if dart else r.trough_12h_min),
                    window=(
                        "8–28 min band, +175 to +248 min"
                        if code == "21420"
                        else "valid one-minute burst after +86 min"
                    )
                    if dart
                    else "first 12 h, measured samples",
                    peak_grade="B" if r.grade in ("A", "B") or code in ("pagb", "abur") else "C",
                )
            if code == "pagb" and observed:
                row.update(
                    peak_grade="C",
                    note="Agency confirms the site. The largest positive whole-window excursion precedes plausible arrival. Raw-window extrema have uncertain tsunami attribution.",
                )
            if observed and not dart:
                row.update(
                    crest_low_m=r.crest_12h_m_low,
                    crest_high_m=r.crest_12h_m_high,
                    trough_low_m=r.trough_12h_m_low,
                    trough_high_m=r.trough_12h_m_high,
                    measured_fraction_12h=r.measured_fraction_12h,
                )
            rows.append(row)

    ncei = json.loads((ROOT / "data/ncei/event6173.json").read_text())["items"]
    for item in ncei:
        at, mt = catalogue_time(item, "arr"), catalogue_time(item, "maxWaveArr")
        mode = item["typeMeasurementId"]
        name = item["locationName"]
        h = item.get("runupHt")
        note = "NCEI catalogue. A reported unsigned height has no first polarity."
        if "TALENGEN" in name:
            note = "Catalogue arrival 01:20 follows its own maximum at 01:12. BMKG gives 01:20 as a maximum."
        elif name in (
            "TAHUNA",
            "KEDI",
            "SITARO (ULU SIAU)",
            "MELONGUANE",
            "PALELEH",
            "TANJUNG SIDUPA",
            "TERNATE",
            "BITUNG",
        ):
            note = "Catalogue arrival coincides with the time BMKG assigns to a measured maximum. Independent onset is uncertain."
        elif name.startswith("KEMA"):
            note = "Catalogue arrival 00:00 coincides with the early regional disturbance. Later resolved local packet is a separate measurement."
        rows.append(
            dict(
                station=name,
                agency="NOAA NCEI",
                code=item["id"],
                lat=item["latitude"],
                lon=item["longitude"],
                coordinate_basis="NCEI catalogue",
                quantity={
                    1: "catalogued impact",
                    2: "catalogue gauge height",
                    3: "catalogue offshore pressure height",
                }[mode],
                height_m=h,
                arrival_utc=at,
                arrival_grade=(
                    "C"
                    if at
                    and (
                        name.startswith(("KEMA", "TALENGEN"))
                        or name
                        in (
                            "TAHUNA",
                            "KEDI",
                            "SITARO (ULU SIAU)",
                            "MELONGUANE",
                            "PALELEH",
                            "TANJUNG SIDUPA",
                            "TERNATE",
                            "BITUNG",
                        )
                    )
                    else "A"
                    if at
                    else None
                ),
                maximum_utc=mt,
                period_min=item.get("period"),
                grade="A" if h is not None else "U",
                datum="catalogued wave amplitude" if mode in (2, 3) else None,
                note=note,
                source=NCEI,
            )
        )

    shared = ROOT / "data"
    for a in pd.read_csv(shared / "field/tide_stations_agencies.csv", comment="#").itertuples():
        base = dict(
            station=a.station,
            agency=a.agency,
            lat=a.lat,
            lon=a.lon,
            quantity="gauge maximum",
            datum="normal tide",
            grade="A",
            crest_m=a.crest_m,
        )
        if a.agency == "NAMRIA":
            base.update(
                coordinate_basis="IOC" if a.station == "Davao" else "approximate port or municipality",
                crest_utc=a.time_utc,
                trough_m=a.trough_m,
                source=NAMRIA,
                note="Philippine time UTC+8. Slide 12 gives a crest time only. Disturbances 08:00 to 11:00 local.",
            )
            if a.station == "Davao":
                base.update(
                    trough_grade="C",
                    note="Crest at 02:45 UTC matches IOC. The -1.220 m trough very likely includes the isolated radar error at +128.3 min. Time of trough unpublished.",
                )
        else:
            base.update(
                coordinate_basis="gauge location from NCEI",
                arrival_utc=a.time_utc,
                source=PH,
                secondary_source=NCEI,
                note="PHIVOLCS publishes preliminary heights. The individual first-arrival minute is from NCEI. The preceding chronology is independent of crest time.",
            )
        rows.append(base)
    for site in ["General Santos", "Polloc (Cotabato)", "Mati", "Jolo"]:
        rows.append(
            dict(
                station=site,
                agency="NAMRIA",
                quantity="station listed without event value",
                grade="U",
                source=NAMRIA.replace("page=12", "page=11"),
                note="Network site. No event measurement in slide 12.",
            )
        )

    paleleh = next(x for x in ncei if x["locationName"] == "PALELEH")
    for num, end in [(3, "005300"), (4, "014900")]:
        page = (ROOT / f"data/bmkg/bulletin{num}.txt").read_text()
        regex = r"^\s*([A-Z0-9-]+)\s+(INDONESIA|PHILIPPINES)\s+([\d.]+)N\s+([\d.]+)E\s+([\d.]+)\s+(\d\d:\d\d)\s+Jun (\d+), 2026"
        found = re.findall(regex, page, re.M)
        assert len(found) == {3: 4, 4: 9}[num], (num, found)
        for name, _, lat, lon, h, tm, day in found:
            corrected = name == "PALELEH"
            r = dict(
                station=name,
                agency=f"BMKG bulletin {num}",
                quantity="maximum observed to bulletin time",
                grade="A",
                reported_lat=lat,
                reported_lon=lon,
                lat=paleleh["latitude"] if corrected else float(lat),
                lon=paleleh["longitude"] if corrected else float(lon),
                coordinate_basis="NCEI gauge position" if corrected else "BMKG gauge position",
                height_m=float(h),
                maximum_utc=f"2026-06-{int(day):02}T{tm}:00",
                source=BMKG + end,
                datum="agency amplitude, sign unspecified",
                note="InaTSP table is UTC. Domestic bulletins use WIB (UTC+7).",
            )
            if corrected:
                r["note"] += " Report gives 1.45 N. Corrected position is from NCEI."
            if "MELONGUANE" in name:
                r.update(
                    note="Same minute in both bulletins. Bulletin 3 gives 0.19 m and bulletin 4 gives 0.32 m.",
                    grade="C",
                )
            rows.append(r)

    for p in sorted((ROOT / "data/noaa").glob("ptwc*.txt")):
        no = int(p.stem[4:])
        pattern = r"^\s*(.*?)\s+(\d+\.\d+)([NS])\s+(\d+\.\d+)([EW])\s+(\d{4})\s+(\d+\.\d+)M/[^\n]*?FT\s+(\d+)\s*$"
        for name, la, ns, lo, ew, tm, h, period in re.findall(pattern, p.read_text(), re.M):
            rows.append(
                dict(
                    station=name.strip(),
                    agency=f"PTWC message {no}",
                    lat=float(la) * (1 if ns == "N" else -1),
                    lon=float(lo) * (1 if ew == "E" else -1),
                    coordinate_basis="PTWC rounded to 0.1 degree",
                    quantity="reported maximum wave in message",
                    datum="normal tide",
                    height_m=float(h),
                    maximum_utc=f"2026-06-{7 if tm[:2] == '23' else 8:02}T{tm[:2]}:{tm[2:]}:00",
                    period_min=int(period),
                    grade="A",
                    source=PTWC.format(no),
                    note="A later message may describe a smaller, later wave. Repeated agency rows are not independent observations.",
                )
            )
    f = pd.read_csv(shared / "field/tsunami_field_phivolcs.csv", comment="#")
    for r in f.itertuples():
        when = str(r.time_min).split("-") if pd.notna(r.time_min) else []
        rows.append(
            dict(
                station=r.site + ", " + r.municipality,
                agency="PHIVOLCS Quick Response Team",
                lat=r.lat,
                lon=r.lon,
                coordinate_basis="approximate barangay or town centre",
                quantity="field survey and eyewitness",
                runup_m=r.runup_m,
                inundation_m=r.inundation_m,
                field_wave_m=r.wave_m,
                first_polarity=r.first,
                onset_earliest_min=float(when[0]) if when else None,
                onset_latest_min=float(when[-1]) if when else None,
                grade="C",
                datum="field vertical reference unspecified",
                note=r.notes,
                source=FIELD,
            )
        )
        if r.site == "Bantogon":
            rows[-1].update(
                lat=6.5345,
                lon=124.0551,
                coordinate_basis="PhilAtlas barangay centre, survey point unknown",
                secondary_source="https://www.philatlas.com/mindanao/r12/sultan-kudarat/kalamansig/bantogon.html",
                note="Boats at the dock collided with stilt houses. Bantogon is also known as Santa Clara. This and the Santa Clara row need not represent separate communities.",
            )
    tal = next(x for x in ncei if x["locationName"].startswith("TALENGEN"))
    rows.append(
        dict(
            station="Sulawesi (consistent with Talengen)",
            agency="PSSMGE presentation",
            lat=tal["latitude"],
            lon=tal["longitude"],
            coordinate_basis="inferred from matching NCEI value",
            height_m=0.83,
            quantity="reported regional wave height",
            grade="C",
            secondary_source=NCEI,
            note="Transcribed from the PSSMGE slides. Same 0.83 m as NCEI Talengen. Site match inferred.",
        )
    )
    table = pd.DataFrame(rows)
    for key in ("arrival", "maximum", "crest", "trough", "first_lobe_time"):
        stamp = pd.to_datetime(table[key + "_utc"], format="mixed")
        table[key + "_utc"] = stamp.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        table[key + "_min"] = (stamp - ORIGIN).dt.total_seconds() / 60
    cols = "agency station code sensor lat lon coordinate_basis quantity datum grade onset_earliest_min onset_latest_min arrival_utc arrival_min first_polarity resolved_lobe_polarity first_lobe_m first_amplitude_unc_m first_lobe_time_utc first_lobe_time_min height_m maximum_utc maximum_min crest_m crest_utc crest_min trough_m trough_utc trough_min runup_m inundation_m field_wave_m period_min".split()
    table[cols + [c for c in table if c not in cols]].to_csv(
        RES / "observations.csv", index=False, float_format="%.6g"
    )
    print(table.groupby("agency", sort=False).size().to_string())


if __name__ == "__main__":
    main()
