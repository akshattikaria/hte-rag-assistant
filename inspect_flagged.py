import json
from pathlib import Path

flagged = [
    "course_name_change_2019_20", "diploma_pharmacy_admission_verification_2025_26",
    "exam_fee_exemption_famine_2019", "girls_free_education_2024", "nep_2020_letter_to_vcs_2024",
    "foreign_scholarship_2022_23", "foreign_scholarship_2023_24", "increase_nri_pio_oci_seats_2019",
    "mht_cet_2024_result_circular", "nri_oci_pio_seats_2020_21", "ug_pg_unaided_institutes_2023",
    "unaided_colleges_approved_courses_2020", "nsp_otr_notification_2024_25",
    "pharmacy_intake_approval_2025_26", "ug_pg_intake_approval_2025_26", "performance_budget_2024_25",
]

for doc_id in flagged:
    p = Path("data/processed") / f"{doc_id}.json"
    if not p.exists():
        print(f"=== {doc_id} === FILE NOT FOUND")
        continue
    doc = json.loads(p.read_text(encoding="utf-8"))
    print(f"=== {doc_id} ===")
    for pg in doc["pages"]:
        t = pg.get("text", "")
        preview = t[:100].replace("\n", " ")
        print(f"  page {pg['page_number']}: needs_ocr={pg.get('needs_ocr')}, len={len(t)}, preview={preview!r}")
    print()