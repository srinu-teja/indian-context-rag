"""
Agentic Workflow System (Task 5 Component)
Powered by real LLM inference via Google Gemini API.
"""

import os
import json
import re
from typing import List, Tuple
from .schemas import EvidencePassage

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

def get_working_model_name():
    print("🔍 Searching for a working Gemini model for your API key...")
    try:
        available = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        candidates = [m for m in available if '2.5' not in m]  # Skip deprecated 2.5 models
        for name in candidates:
            try:
                genai.GenerativeModel(name).generate_content("test")
                return name
            except Exception:
                continue
    except Exception:
        pass
    return 'models/gemini-1.5-flash-latest' # Absolute fallback

class AgentSystem:
    def __init__(self):
        self.agent_logs: List[str] = []
        self.api_key = os.environ.get("GEMINI_API_KEY")
        
        self.use_mock = False
        if not HAS_GENAI or not self.api_key:
            print("\n" + "!"*80)
            print("WARNING: 'google-generativeai' not installed OR 'GEMINI_API_KEY' not found!")
            self.use_mock = True
        else:
            genai.configure(api_key=self.api_key)
            target_model = get_working_model_name()
            self.model = genai.GenerativeModel(target_model)
            print(f"✅ AgentSystem automatically connected to: {target_model}")

    def _log(self, agent_name: str, action: str):
        self.agent_logs.append(f"[{agent_name}] {action}")

    def _extract_json(self, text: str) -> dict:
        """Robustly extracts JSON from LLM output, handling markdown blocks."""
        try:
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            return json.loads(text.strip())
        except Exception:
            return {}

    def ocr_evaluator_agent(self, passage: EvidencePassage) -> Tuple[str, float]:
        """Autonomous Uncertainty Routing using Real LLM."""
        self._log("OCR Evaluator Agent", f"Analyzing degraded text from source {passage.id} (Conf: {passage.ocr_conf}).")
        
        if self.use_mock:
            decision = "DISCARD" if passage.ocr_conf is not None and passage.ocr_conf < 0.50 else "KEEP_PARTIAL"
            return decision, 0.75 if decision == "KEEP_PARTIAL" else 0.0

        prompt = f"""
        You are an OCR Evaluation Agent. Read this degraded text with OCR confidence {passage.ocr_conf}:
        '{passage.text}'
        Is the text completely unreadable/garbage, or can some partial meaning be understood?
        Reply with exactly one word: either 'DISCARD' or 'KEEP_PARTIAL'.
        """
        response = self.model.generate_content(prompt).text.strip().upper()
        decision = "DISCARD" if "DISCARD" in response else "KEEP_PARTIAL"
        self._log("OCR Evaluator Agent", f"Live LLM Decision: {decision}")
        return decision, 0.75 if decision == "KEEP_PARTIAL" else 0.0

    def semantic_contradiction_agent(self, passages: List[EvidencePassage]) -> Tuple[bool, str]:
        """Deep semantic reasoning via Real LLM."""
        self._log("Semantic Contradiction Agent", f"Analyzing {len(passages)} passages in parallel.")
        
        if self.use_mock:
            return False, "Mock: No major semantic contradictions found."

        passages_text = "\n".join([f"Source [{p.id}]: {p.text}" for p in passages])
        prompt = f"""
        You are a Semantic Contradiction Agent. Analyze these sources for narrative divergence, debates, or factual contradictions.
        {passages_text}
        
        Output MUST be valid JSON with two keys:
        - "has_conflict": true or false
        - "reasoning": "1-sentence explanation of what the sources agree or disagree on"
        """
        response_text = self.model.generate_content(prompt).text
        data = self._extract_json(response_text)
        
        has_conflict = data.get("has_conflict", False)
        reasoning = data.get("reasoning", "Semantic analysis completed.")
        self._log("Semantic Contradiction Agent", f"Live LLM Output: {reasoning}")
        return has_conflict, reasoning

    def drafting_agent(self, query: str, passages: List[EvidencePassage], language: str) -> str:
        """Generates the final summary using Real LLM with strict anti-hallucination rules."""
        self._log("Drafting Agent", f"Drafting summary for query: '{query[:30]}...'")
        
        if self.use_mock:
            return f"Mock Draft for {query}. Citations: [{passages[0].id}]"

        passages_text = "\n".join([f"Source [{p.id}]: {p.text}" for p in passages])
        lang_instruction = "Hindi (Devanagari script)" if language == "hi" else "English"
        prompt = f"""
        You are a Drafting Agent. Answer this query: "{query}"
        Language: {lang_instruction}
        
        Rules:
        1. Base your answer STRICTLY on the provided sources.
        2. Insert inline citations exactly like [S1] or [S2] where appropriate.
        3. Keep it to 3-4 concise sentences.
        4. CRITICAL: Please be very careful not to hallucinate. Only state facts explicitly found in the sources.
        
        Sources:
        {passages_text}
        """
        draft = self.model.generate_content(prompt).text.strip()
        self._log("Drafting Agent", "Live LLM generated the final summary (Anti-Hallucination active).")
        return draft

    def clear_logs(self):
        self.agent_logs = []
