# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Pooled errors for all direct Gaussian sources compared with the reciprocal calculations."""

from units import HERE, read_rows


def table(records, show_article=True):
    quoted = {r["station"]: r["article_pct"] for r in read_rows("agreement.csv")}
    lines = ["Station     Units  Samples per unit   Scope      Relative RMS (%)  Correlation"]
    if show_article:
        lines[0] += "   Article (%)"
    for row in records:
        lines.append(f"{row['station']:11} {int(row['units']):5d}  {int(row['samples']):16d}   "
                     f"{row['scope']:8}  {100 * float(row['relative_rms']):16.5f}  "
                     f"{float(row['correlation']):11.8f}")
        if show_article and quoted[row["station"]]:
            lines[-1] += f"   {quoted[row['station']]:>11}"
    return "\n".join(lines)


if __name__ == "__main__":
    result = table(read_rows("agreement.csv"))
    print(result)
    target = HERE / "results/table_reciprocity.txt"
    target.parent.mkdir(exist_ok=True)
    target.write_text(result + "\n")
