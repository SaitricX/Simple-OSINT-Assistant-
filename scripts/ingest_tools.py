import json
import re
from pathlib import Path

SOURCE = Path("data/raw/tools/tools.json")
OUTPUT = Path("data/processed/tools.jsonl")

def clean_url(url):
    match = re.match(r"\[.*?\]\((https?://.*?)\)", url)
    return match.group(1) if match else url

with SOURCE.open(encoding="utf-8") as f:
    tools = json.load(f)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

count = 0

with OUTPUT.open("w", encoding="utf-8") as out:
    for tool in tools:
        record = {
            "text": (
                f"Tool: {tool.get('name', '')}\n"
                f"Category: {tool.get('category', '')}\n"
                f"Description: {tool.get('description', '')}\n"
                f"Price: {tool.get('price', 'Unknown')}\n"
                f"Note: {tool.get('note', 'None')}\n"
                f"Website: {clean_url(tool.get('url', ''))}"
            ),
            "metadata": {
                "name": tool.get("name", ""),
                "category": tool.get("category", ""),
                "url": clean_url(tool.get("url", "")),
                "price": tool.get("price", "Unknown"),
                "source": "onionbag2/osint-tools"
            }
        }

        out.write(json.dumps(record, ensure_ascii=False) + "\n")
        count += 1

print(f"Processed {count} tools.")
print(f"Saved to: {OUTPUT}")