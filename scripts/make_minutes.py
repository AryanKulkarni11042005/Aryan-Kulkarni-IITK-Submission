import json

from vaidh.core.access import NOT_AVAILABLE, write_matter_artifact
from vaidh.review.minutes import SECTIONS, minutes_for

MATTERS = ("matter-a", "matter-b")


def print_minutes(minutes: dict) -> None:
    for section in SECTIONS:
        print(f"\n{section.replace('_', ' ').title()} ({len(minutes[section])})")
        for entry in minutes[section]:
            extra = ""
            if "owner" in entry:
                extra = f" | owner: {entry['owner']} | deadline: {entry['deadline']}"
            if "date" in entry:
                extra = f" | date: {entry['date']}"
            if entry["status"] != "open":
                extra += f" | {entry['status']} by {entry['replaced_by']['span_id']}"
            print(
                f"  [{entry['span_id']} {entry['turn_id']} {entry['offset_start']}-{entry['offset_end']}] "
                f"{entry['speaker']}: {entry['text']}{extra}"
            )


def main() -> None:
    for matter_id in MATTERS:
        minutes = minutes_for(matter_id)
        if minutes == NOT_AVAILABLE:
            print(f"\n{matter_id}: meeting minutes {NOT_AVAILABLE}")
            continue
        path = write_matter_artifact(matter_id, "minutes.json", json.dumps(minutes, indent=2, ensure_ascii=False))
        print(f"\n{matter_id}: minutes saved to {path.name} in its matter folder")
        print_minutes(minutes)


if __name__ == "__main__":
    main()
