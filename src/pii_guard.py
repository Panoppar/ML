"""PII guard, ported verbatim from kmch-ml's own notebook (cell 1.3).
Defense in depth: every SQL source this project reads from is already
pre-aggregated (nothing here ever queries gold.fact_factory directly, which
carries factory_name -- itself one of the PII_HINTS below), but this guard
runs against every loaded DataFrame anyway, matching the source notebook's
own "stop immediately if a PII-shaped column shows up" rule."""

PII_HINTS = [
    "ผู้ประกอบการ", "โทร", "phone", "tel", "owner", "operator", "ชื่อโรงงาน", "factory_name",
    "เลขทะเบียน", "registration", "ที่อยู่", "address", "เลขประจำตัว", "id_card",
]


def guard_pii(df, name: str) -> None:
    hits = [c for c in df.columns if any(h.lower() in str(c).lower() for h in PII_HINTS)]
    if hits:
        raise RuntimeError(
            f"พบคอลัมน์ที่อาจเป็น PII ใน {name}: {hits} — หยุดทำงาน ห้ามใช้ไฟล์รายโรงงานบน Colab (§2, §3.6)"
        )
