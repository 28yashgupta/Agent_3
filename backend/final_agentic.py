from typing import TypedDict, List
import requests
from bs4 import BeautifulSoup
import google.generativeai as genai
from browserbase import Browserbase
import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
import pandas as pd
import json
from urllib.parse import urlparse

load_dotenv()

# =========================================================
# GEMINI CONFIGURATION
# =========================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

BROWSERBASE_API_KEY = os.getenv("BROWSERBASE_API_KEY")
bb = Browserbase(api_key=BROWSERBASE_API_KEY)

# internal_courses_df = pd.read_excel("internal_courses_dummy.xlsx")
# INTERNAL_COURSES_JSON = internal_courses_df.to_dict(orient="records")

model = genai.GenerativeModel(model_name="gemini-2.5-flash")

def is_valid_learning_url(url):

    blocked_extensions = [
        ".pdf",
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".svg",
        ".zip",
        ".ppt",
        ".pptx"
    ]

    blocked_domains = [
        "news.google.com",
        "reuters.com",
        "bloomberg.com",
        "cnn.com",
        "bbc.com"
    ]

    if any(url.lower().endswith(ext)
           for ext in blocked_extensions):
        return False

    if any(domain in url
           for domain in blocked_domains):
        return False

    return True

def call_gemini(prompt: str) -> str:
    try:
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0,
                "top_p": 0.95,
                "max_output_tokens": 8192,
            },
        )
        return response.text.strip()
    except Exception as e:
        print(f"Gemini Error: {e}")
        return ""


def safe_json_loads(text):
    if not text:
        print("Empty Response Received")
        return []
    try:
        text = text.strip()
        text = text.replace("```json", "")
        text = text.replace("```", "")
        start = text.find("[")
        if start != -1:
            text = text[start:]
        end = text.rfind("]")
        if end != -1:
            text = text[: end + 1]
        return json.loads(text)
    except Exception as e:
        print("JSON Parse Error:", e)
        print("\nRAW RESPONSE:")
        print(text)
        return []


# =========================================================
# TOOLS
# =========================================================

def search_web(query: str, max_results: int = 5):
    try:
        response = bb.search.web(query=query, num_results=max_results)
        results = []
        for item in response.results:
            results.append(
                {
                    "title": getattr(item, "title", ""),
                    "href": getattr(item, "url", ""),
                    "snippet": getattr(item, "snippet", ""),
                }
            )
        return results
    except Exception as e:
        print(f"Browserbase Search Error: {e}")
        return []


def scrape_course_page(url: str):
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        response = requests.get(url, headers=headers, timeout=20)
        if response.status_code != 200:
            return ""
        soup = BeautifulSoup(response.text, "html.parser")
        for script in soup(["script", "style"]):
            script.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return text[:10000]
    except Exception as e:
        print(f"Scrape Error ({url}): {e}")
        return ""


# =========================================================
# STATE
# =========================================================

class AgentState(TypedDict):
    role: str
    function: str
    skill: str
    # skills_description: str
    common_context: str
    # Intermediate state fields
    internal_courses: list          # Output of Node 1
    search_results: list            # Output of Node 2 (raw search results)
    external_raw_data: list         # Output of Node 3 (scraped + extracted)
    merged_courses: str             # Output of Merge Node
    learning_recommendations: list  # Output of Node 4 (final)
    catalog_courses: list


# =========================================================
# NODE 1: INTERNAL COURSE PARSER
# Parses internal Excel courses and selects relevant ones
# =========================================================

def parse_internal_courses(state: AgentState) -> AgentState:
    print("\n[Node 1] Parsing Internal Courses...")

    role = state["role"]
    skill = state["skill"]
    internal_courses_json = state["catalog_courses"]

    internal_prompt = f"""
You are an expert learning advisor.

Skill:
{skill}

Business Context:
{state.get("common_context")}

Available Internal Courses:

{json.dumps(internal_courses_json, indent=2)}

Select the most relevant internal courses related to skill only. Also consider business context wherever necessary. 

Consider:
- skill relevance
- future learning value

Rules:
- If an internal course has training_delivery_type = "On-Prem" or has some other location like "Dubai","UK" etc. preserve it exactly.
- For internal courses, use the URL only if it exists in the provided data.
- Never generate, infer, guess, or hallucinate a URL.
- If URL is missing, null, NaN, or blank in the source data, return "".
- Do not replace missing URLs with provider websites or search results.

Return ONLY JSON.

[
{{
"training_name":"",
"training_delivery_type":"",
"training_location":"",
"training_description":"",
"reason_for_recommendation":"",
"url":""
}}
]
"""

    internal_courses_raw = call_gemini(internal_prompt)

    print("\nRAW INTERNAL COURSES:")
    print(internal_courses_raw)

    internal_courses = safe_json_loads(internal_courses_raw)

    print("\nPARSED INTERNAL COURSES:")
    print(internal_courses)

    return {"internal_courses": internal_courses}


# =========================================================
# NODE 2: SEARCH AGENT
# Creates search query and retrieves web results
# =========================================================

def search_external_courses(state: AgentState) -> AgentState:
    print("\n[Node 2] Searching External Courses...")

    role = state["role"]
    skill = state["skill"]

    query_prompt = f"""
Create ONE search query for finding:

- certifications
- bootcamps
- online courses
- professional training

Domain:
{skill}

Common Context:
{state.get("common_context")}

Return a simple natural language search query.
The search query should not exceed 200 characters.
Treat the skill as a single business capability.
Do not broaden the search to generic safety, compliance, leadership, or awareness topics unless they are explicitly part of the skill.
Do NOT use:
- OR
- AND
- parentheses
- boolean operators
"""

    search_query = call_gemini(query_prompt)
    print(f"\nSearch Query: {search_query}")

    search_results = search_web(search_query, max_results=7)
    print(search_results)
    print(f"\nSearch Results Count: {len(search_results)}")

    return {"search_results": search_results}


# =========================================================
# NODE 3: SCRAPE & EXTRACT AGENT
# Scrapes trusted course pages and extracts structured info
# =========================================================

def scrape_and_extract_courses(state: AgentState) -> AgentState:
    print("\n[Node 3] Scraping and Extracting External Course Details...")

    search_results = state["search_results"]
    training_data = []

    trusted_sites = [
        "coursera.org",
        "udemy.com",
        "deeplearning.ai",
        "edx.org",
    ]

    print("\n========================")
    print("SCRAPING COURSES")
    print("========================")
    print(state["common_context"])

    for result in search_results:
        url = result.get("href", "")

        # if not any(site in url for site in trusted_sites):
        #     continue
        if not is_valid_learning_url(url):
           continue

        print(f"Scraping: {url}")

        scraped_content = scrape_course_page(url)

        if len(scraped_content) < 500:
            continue

        extraction_prompt = f"""
You are an expert learning-program extractor.

Extract the following information.

Training Name
Training Delivery Type
Training Location
Training Description

Training Delivery Type examples:
- Certification
- Online Course
- Professional Certificate
- Bootcamp

Location examples:
- Online
- Hybrid
- USA
- India

Training Description:
It must not be more than 40 words. It does not contain any questions.
Return JSON ONLY.

Example:

{{
    "training_name":"",
    "training_delivery_type":"",
    "training_location":"",
    "training_description":""
}}

Content:

{scraped_content}
"""

        extracted_info_raw = call_gemini(extraction_prompt)

        # Parse Gemini's JSON response into a dict immediately
        # so external_raw_data is a clean list of course dicts (no Gemini needed at merge)
        try:
            extracted_info_raw = extracted_info_raw.strip()
            extracted_info_raw = extracted_info_raw.replace("```json", "").replace("```", "")

            parsed_data = json.loads(extracted_info_raw)

        except Exception as e:
            print(f"Extraction Parse Error for {url}: {e}")
            parsed_data = None


        if isinstance(parsed_data, dict):

            parsed_data["url"] = url
            training_data.append(parsed_data)

        elif isinstance(parsed_data, list):

            for course in parsed_data:

                if isinstance(course, dict):

                    course["url"] = url
                    training_data.append(course)

        print(training_data)

    return {"external_raw_data": training_data}





# =========================================================
# MERGE NODE: MERGE INTERNAL + EXTERNAL COURSES
# Pure Python — zero Gemini calls, zero hallucination risk.
# Internal fields are preserved byte-for-byte from Node 1.
# External dicts are already parsed in Node 3.
# =========================================================

def merge_courses(state: AgentState) -> AgentState:
    print("\n[Merge Node] Merging Internal and External Courses (pure Python)...")

    internal_courses = state["internal_courses"]   # list of dicts, straight from Node 1
    external_courses = state["external_raw_data"]  # list of dicts, parsed in Node 3

    # Tag source for transparency — helps debugging, does not affect ranking
    for course in internal_courses:
        course.setdefault("source", "internal")

    for course in external_courses:
        course.setdefault("source", "external")
        # Guarantee uniform schema so the ranking prompt never sees missing keys
        course.setdefault("training_name", "")
        course.setdefault("training_delivery_type", "")
        course.setdefault("training_location", "")
        course.setdefault("training_description", "")
        course.setdefault("reason_for_recommendation", "")
        # url was already attached in Node 3

    merged: list = internal_courses + external_courses

    print(f"  Internal courses : {len(internal_courses)}")
    print(f"  External courses : {len(external_courses)}")
    print(f"  Total merged     : {len(merged)}")

    # Serialise once; rank_and_recommend inserts it straight into its prompt
    return {"merged_courses": json.dumps(merged, indent=2)}

# =========================================================
# NODE 4: FINAL RANKING & RECOMMENDATION AGENT
# Ranks all merged courses and returns top 5
# =========================================================

def rank_and_recommend(state: AgentState) -> AgentState:
    print("\n[Node 4] Ranking and Generating Final Recommendations...")

    role = state["role"]
    skill = state["skill"]
    all_courses = state["merged_courses"]

    recommendation_prompt = f"""
You are a senior enterprise learning advisor.

Role:
{role}

Function:
{state["function"]}

Domain:
{skill}

Available Courses:

{all_courses}

Task:

Rank all courses.

Internal and External courses
should compete equally.

Important Note: Common Context:
{state.get("common_context")}
Criteria:

1. Skill relevance(70%)
2. Aligment with business context(20%)
3. Learning Value(10%)

Reason for recommendation : It should not be more than 40 words
Return ONLY TOP 5 courses.

JSON:

[
{{
"training_name":"",
"training_delivery_type":"",
"training_location":"",
"training_description":"",
"reason_for_recommendation":"",
"url":""
}}
]
Return ONLY a valid JSON array.

Do NOT use:
- markdown
- code blocks
- explanations
- comments

Output must start with [
and end with ]
Rules:

- At most 5 courses
- Best course first
- No duplicates
- Return VALID JSON ONLY
- Preserve URL exactly as provided.
- Never generate or infer a URL.
- If url is empty in input, return empty string.
- Do not replace missing URLs with provider websites.
"""

    recommendations = call_gemini(recommendation_prompt)

    recommendations_json = safe_json_loads(recommendations)
    print("Parsed Recommendations:")
    print(recommendations_json)
    print("Count:", len(recommendations_json))

    return {"learning_recommendations": recommendations_json}


# =========================================================
# BUILD GRAPH
# =========================================================

builder = StateGraph(AgentState)

# Register all nodes
builder.add_node("parse_internal_courses", parse_internal_courses)
builder.add_node("search_external_courses", search_external_courses)
builder.add_node("scrape_and_extract_courses", scrape_and_extract_courses)
builder.add_node("merge_courses", merge_courses)
builder.add_node("rank_and_recommend", rank_and_recommend)

# Set entry point
builder.set_entry_point("parse_internal_courses")

# Wire the pipeline sequentially
builder.add_edge("parse_internal_courses", "search_external_courses")
builder.add_edge("search_external_courses", "scrape_and_extract_courses")
builder.add_edge("scrape_and_extract_courses", "merge_courses")
builder.add_edge("merge_courses", "rank_and_recommend")
builder.add_edge("rank_and_recommend", END)

graph = builder.compile()


# =========================================================
# MAIN RUNNER — unchanged logic
# =========================================================

def run_recommendation(input_excel_path, catalog_excel_path, output_excel_path, common_context=""):

    employee_df = pd.read_excel(input_excel_path)
    internal_courses_df = pd.read_excel(catalog_excel_path)

    internal_courses_json = internal_courses_df.to_dict(
        orient="records"
    )

    output_rows = []

    for index, row in employee_df.iterrows():

        print(f"\nProcessing Row {index+1}")

        skills = row["skills"]

        if isinstance(skills, str):
            skills = [s.strip() for s in skills.split(",")]

        for skill in skills:

            state = {
                "role": row["role"],
                "function": row["function"],
                #"skills_description":row["skills_description"],
                "skill": skill,
                "common_context": common_context,
                "catalog_courses": internal_courses_json,
                # Initialize intermediate fields
                "internal_courses": [],
                "search_results": [],
                "external_raw_data": [],
                "merged_courses": "",
                "learning_recommendations": [],
            }

            result = graph.invoke(state)

            recommendations = result["learning_recommendations"]

            for course in recommendations:
                output_rows.append(
                    {
                        "function": row["function"],
                        "role": row["role"],
                        "skill": skill,
                        "Training_name": course.get("training_name", ""),
                        "Training_delivery_type": course.get("training_delivery_type", ""),
                        "Training_location": course.get("training_location", ""),
                        "Training_description": course.get("training_description", ""),
                        "reason": course.get("reason_for_recommendation", ""),
                        "url": course.get("url", ""),
                    }
                )

    final_df = pd.DataFrame(output_rows)

    final_df.to_excel("employee_learning_recommendations.xlsx", index=False)
    print("\nRecommendations saved successfully!")

    final_df.to_excel(output_excel_path, index=False)