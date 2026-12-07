import os
import re
import xml.etree.ElementTree as ET
from email.parser import BytesParser
from email.policy import default
from pathlib import Path

import msal # type: ignore
import requests
from dotenv import load_dotenv # type: ignore

load_dotenv()
CLIENT_ID = os.getenv("ONENOTE_CLIENT_ID")
TENANT = os.getenv("ONENOTE_TENANT", "common")
if not CLIENT_ID:
    raise ValueError(
        "Please ensure you have a .env file in the root directory containing ONENOTE_CLIENT_ID"
    )
if not TENANT:
    raise ValueError(
        "Please ensure you have a .env file in the root directory containing ONENOTE_TENANT"
    )
AUTHORITY = f"https://login.microsoftonline.com/{TENANT}"
SCOPES = ["Notes.Read", "User.Read"]
INKML_NS = {"ink": "http://www.w3.org/2003/InkML"}

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEX_DIR = PROJECT_ROOT / "data/finetuning/tex"
OUTPUT_DIR = PROJECT_ROOT / "data/finetuning/inkml"

def authenticate():
    app = msal.PublicClientApplication(CLIENT_ID, authority=AUTHORITY)
    flow = app.initiate_device_flow(scopes=SCOPES)
    if "user_code" not in flow:
        raise RuntimeError(f"Device flow failed: {flow}")
    
    print(flow["message"])
    result = app.acquire_token_by_device_flow(flow)
    if "access_token" not in result:
        raise RuntimeError(f"Authentication failed: {result.get('error_description', result)}")
    return {"Authorization": f"Bearer {result['access_token']}"}


def list_course_pages(headers, prefix):
    pages = []
    url = "https://graph.microsoft.com/v1.0/me/onenote/pages"
    params = {"$select": "id,title", "$top": 100}
    
    while url:
        response = requests.get(url, headers=headers, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()
        pages.extend(
            page for page in data.get("value", [])
            if prefix in page.get("title", "")
        )
        url = data.get("@odata.nextLink")
        params = None
    return pages


def parse_multipart(response):
    header_block = "".join(
        f"{key}: {value}\r\n"
        for key, value in response.headers.items()
        if key.lower() != "content-length"
    )
    message = BytesParser(policy=default).parsebytes(
        (header_block + "\r\n").encode() + response.content
    )

    inkml_text = None
    for part in message.walk():
        if part.is_multipart():
            continue
        content_type = part.get_content_type().lower()
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        decoded = payload.decode("utf-8", errors="replace")
        if inkml_text is None and ("inkml" in content_type or part.get_filename() == "inkml"):
            inkml_text = decoded
            break
            
    return inkml_text


def summarize_inkml(inkml_text):
    root = ET.fromstring(inkml_text)
    traces = root.findall(".//ink:trace", INKML_NS)
    groups = root.findall(".//ink:traceGroup", INKML_NS)
    annotations = root.findall(".//ink:annotation", INKML_NS)
    
    return {
        "traces": len(traces), # sanity check so i make sure inkml perfectly matches the filled ribbons from each pdf based on this value
        "trace_groups": len(groups), # these traces show that they are grouped in one single group if len(groups)==1, meaning that the api can not solve the granularity of handwritten sections by itself
        "annotations": len(annotations), # if annotations==0 means that Microsoft did not label any of the strokes as "Math" or "Text"
    }

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Authenticating with Microsoft Graph...")
headers = authenticate()

print("Fetching page list...")
pages = list_course_pages(headers, prefix="") # prefix=="" means that we want to fetch all pages, regardless of their page title

valid_titles = set()
if TEX_DIR.exists():
    for tex_file in TEX_DIR.glob("*.tex"): 
        valid_titles.add(tex_file.stem)
else:
    print(f"Warning: {TEX_DIR} not found, no filtering will be applied")

filtered_pages = []
for page in pages:
    page_title = page.get("title", "")
    
    if page_title in valid_titles:
        page["exact_tex_name"] = page_title
        filtered_pages.append(page)

pages = sorted(filtered_pages, key=lambda p: p.get("title", ""))
print(f"Found {len(pages)} pages that have a matching .tex file name\n")

for page in pages:
    exact_title = page["exact_tex_name"]
    filename = f"{exact_title.replace('/', '-')}.inkml"
    inkml_path = OUTPUT_DIR / filename
    
    if inkml_path.exists():
        print(f"  Skipping {filename} (already exists)")
        continue

    ink_url = f"https://graph.microsoft.com/beta/me/onenote/pages/{page['id']}/content"
    response = requests.get(
        ink_url,
        headers=headers,
        params={"includeInkML": "true"},
        timeout=120,
    )
    
    if response.status_code != 200:
        print(f"  {exact_title}: HTTP Error {response.status_code}")
        continue

    if "multipart" not in response.headers.get("Content-Type", "").lower():
        print(f"  {exact_title}: Response was not multipart")
        continue

    inkml_text = parse_multipart(response)
    if not inkml_text:
        print(f"  {exact_title}: No InkML part found")
        continue

    inkml_path.write_text(inkml_text, encoding="utf-8")
    summary = summarize_inkml(inkml_text)
    
    print(f"  {exact_title}: saved {filename} (traces={summary['traces']})")

print(f"\nBatch download complete, files saved in: {OUTPUT_DIR}")