"""
Query Expander
---------------
Uses an LLM (Google Gemini) to:
1. Rewrite the raw query into a dense retrieval-optimized string
2. Extract required assessment domains (test type codes)
3. Identify key skills, technologies, and seniority level

Falls back gracefully if LLM call fails.
"""

import json
import logging
import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)

LLM_CFG = CONFIG["llm"]

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}

EXPANSION_PROMPT = """You are an expert in psychometric assessments, talent acquisition, and HR evaluation.

Given the following job description or query, extract structured information to help recommend relevant SHL assessments.

SHL Test Type Codes (use ONLY these):
- A: Ability & Aptitude (cognitive ability, numerical, verbal, logical reasoning)
- B: Biodata & Situational Judgement (SJT, situational questions)
- C: Competencies (competency-based assessments)
- D: Development & 360 (development assessments, 360 feedback)
- E: Assessment Exercises (role play, in-tray, written exercises)
- K: Knowledge & Skills (technical skills, programming languages, domain knowledge)
- P: Personality & Behavior (personality tests, behavioral assessments, OPQ)
- S: Simulations (work simulations, realistic job previews)

Rules for domain selection:
- If query mentions technical skills (programming, tools, software) → include K
- If query mentions collaboration, communication, leadership, teamwork → include P
- If query mentions cognitive ability, analytical thinking, problem solving → include A
- If query mentions entry-level or situational judgment → include B
- If query mentions managerial or leadership roles → include C and P
- Include 1-4 domains. More specific queries need fewer domains.

Return ONLY a valid JSON object with NO markdown, NO explanation, NO backticks:
{{
  "expanded_query": "A detailed retrieval query describing what assessments are needed, including skills, traits, and role context",
  "domains": ["K", "P"],
  "skills": ["Python", "SQL", "data analysis"],
  "seniority": "mid-level",
  "role_type": "technical",
  "reasoning": "Brief explanation of why these domains were chosen"
}}

Query: {query}"""


class QueryExpander:
    """
    LLM-powered query expander using Google Gemini.
    """

    def __init__(self):
        self.provider = LLM_CFG.get("provider", "gemini")
        self.model_name = LLM_CFG.get("model", "gemini-1.5-flash")
        self.temperature = LLM_CFG.get("temperature", 0.0)
        self.max_tokens = LLM_CFG.get("max_tokens", 512)
        self._client = None

    def _get_client(self):
        """Lazy-initialize the LLM client."""
        if self._client is not None:
            return self._client

        if self.provider == "gemini":
            import google.generativeai as genai
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY not set in environment")
            genai.configure(api_key=api_key)
            self._client = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens,
                },
            )
        elif self.provider == "openai":
            from openai import OpenAI
            api_key = os.getenv("OPENAI_API_KEY")
            self._client = OpenAI(api_key=api_key)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

        return self._client

    def expand(self, query: str) -> dict:
        """
        Expand a raw query into structured retrieval signals.

        Returns dict with keys:
            expanded_query, domains, skills, seniority, role_type, reasoning
        """
        try:
            client = self._get_client()
            prompt = EXPANSION_PROMPT.format(query=query[:3000])  # truncate very long JDs

            if self.provider == "gemini":
                response = client.generate_content(prompt)
                raw_text = response.text
            elif self.provider == "openai":
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                raw_text = response.choices[0].message.content

            return self._parse_llm_response(raw_text, query)

        except Exception as e:
            logger.warning(f"LLM query expansion failed: {e}. Using fallback.")
            return self._fallback_expansion(query)

    def _parse_llm_response(self, raw_text: str, original_query: str) -> dict:
        """Parse LLM JSON response, handling common formatting issues."""
        try:
            # Strip markdown code blocks if present
            clean = re.sub(r"```(?:json)?", "", raw_text).strip()
            # Remove trailing commas before } or ]
            clean = re.sub(r",(\s*[}\]])", r"\1", clean)

            parsed = json.loads(clean)

            # Validate domains
            valid_domains = set(TEST_TYPE_MAP.keys())
            parsed["domains"] = [
                d for d in parsed.get("domains", []) if d in valid_domains
            ]
            if not parsed["domains"]:
                parsed["domains"] = self._infer_domains_from_keywords(original_query)

            parsed.setdefault("expanded_query", original_query)
            parsed.setdefault("skills", [])
            parsed.setdefault("seniority", "unspecified")
            parsed.setdefault("role_type", "unspecified")
            parsed.setdefault("reasoning", "")

            return parsed

        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM JSON response: {e}")
            return self._fallback_expansion(original_query)

    def _fallback_expansion(self, query: str) -> dict:
        """
        Rule-based fallback when LLM is unavailable or fails.
        Uses keyword matching to infer domains.
        """
        domains = self._infer_domains_from_keywords(query)
        skills = self._extract_skills_keywords(query)

        return {
            "expanded_query": query,
            "domains": domains if domains else ["K", "P", "A"],
            "skills": skills,
            "seniority": self._infer_seniority(query),
            "role_type": "general",
            "reasoning": "Fallback rule-based expansion",
        }

    def _infer_domains_from_keywords(self, query: str) -> list[str]:
        """Keyword-based domain inference."""
        q = query.lower()
        domains = []

        technical_keywords = [
            "python", "java", "javascript", "sql", "coding", "programming",
            "software", "developer", "engineer", "data science", "machine learning",
            "cloud", "devops", "react", "node", "c++", "api", "database",
        ]
        personality_keywords = [
            "collaborat", "communicat", "teamwork", "leadership", "interpersonal",
            "stakeholder", "relationship", "culture", "personality", "behavior",
            "emotional", "empathy", "influence", "manage people",
        ]
        cognitive_keywords = [
            "analytical", "reasoning", "problem solving", "critical thinking",
            "numerical", "verbal", "logical", "cognitive", "aptitude", "abstract",
        ]
        sjt_keywords = [
            "situational", "judgment", "entry level", "graduate",
        ]
        competency_keywords = [
            "competency", "competencies", "managerial", "leadership assessment",
            "360", "senior manager",
        ]

        if any(k in q for k in technical_keywords):
            domains.append("K")
        if any(k in q for k in personality_keywords):
            domains.append("P")
        if any(k in q for k in cognitive_keywords):
            domains.append("A")
        if any(k in q for k in sjt_keywords):
            domains.append("B")
        if any(k in q for k in competency_keywords):
            domains.append("C")

        return list(dict.fromkeys(domains))  # preserve order, deduplicate

    def _extract_skills_keywords(self, query: str) -> list[str]:
        """Extract likely skill keywords from query."""
        skill_patterns = [
            "python", "java", "javascript", "sql", "r ", "scala", "c++", "c#",
            "react", "angular", "vue", "node.js", "django", "flask", "spring",
            "aws", "azure", "gcp", "docker", "kubernetes", "git",
            "excel", "power bi", "tableau", "sap", "salesforce",
        ]
        q = query.lower()
        found = [s.strip() for s in skill_patterns if s in q]
        return list(set(found))

    def _infer_seniority(self, query: str) -> str:
        q = query.lower()
        if any(k in q for k in ["senior", "lead", "principal", "head of", "director"]):
            return "senior"
        if any(k in q for k in ["junior", "entry", "graduate", "intern", "fresher"]):
            return "junior"
        if any(k in q for k in ["mid", "intermediate", "associate"]):
            return "mid-level"
        return "unspecified"


# Singleton
_expander_instance: QueryExpander | None = None


def get_expander() -> QueryExpander:
    global _expander_instance
    if _expander_instance is None:
        _expander_instance = QueryExpander()
    return _expander_instance
