import json
import os
import sys

# Ensure UTF-8 output encoding for Windows
if sys.stdout.encoding != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

try:
    from rouge_score import rouge_scorer
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False
    print("WARNING: 'rouge_score' library not found. ROUGE metrics will be skipped.")
    print("To install: pip install rouge-score")

try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

from task5.schemas import EvidencePassage
from task5.pipeline import Task5Pipeline

class LLMJudge:
    """Uses Gemini to evaluate summaries on Fluency, Relevance, and Faithfulness."""
    def __init__(self):
        if not HAS_GENAI:
            print("WARNING: 'google-generativeai' not found. LLM-as-a-Judge will be skipped.")
            self.model = None
            return
            
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("WARNING: GEMINI_API_KEY not found. LLM-as-a-Judge will be skipped.")
            self.model = None
        else:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-1.5-flash')

    def evaluate(self, query: str, summary: str, sources: str) -> dict:
        if not self.model:
            return {"fluency": 0, "relevance": 0, "faithfulness": 0}
            
        prompt = f"""
        You are an expert evaluator for a B.Tech project. Grade the following AI-generated summary.
        Query: {query}
        Generated Summary: {summary}
        Source Evidence: {sources}
        
        Provide scores from 1 to 5 (5 is best) for:
        1. "fluency": Is the language natural, grammatically correct, and well-structured?
        2. "relevance": Does it directly and concisely answer the query?
        3. "faithfulness": Are all claims supported by the sources without hallucinations?
        
        Return ONLY a JSON object: {{"fluency": 5, "relevance": 4, "faithfulness": 5}}
        """
        try:
            response = self.model.generate_content(prompt).text
            # Extract JSON block
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            return json.loads(response.strip())
        except Exception as e:
            return {"fluency": 0, "relevance": 0, "faithfulness": 0}

def load_dataset(filepath: str):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_evaluation(dataset_path: str):
    print("=" * 80)
    print(" TASK 5 EVALUATION FRAMEWORK (BTP REPORT METRICS)")
    print("=" * 80)
    
    dataset = load_dataset(dataset_path)
    pipeline = Task5Pipeline()
    llm_judge = LLMJudge()
    
    if HAS_ROUGE:
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        
    total_queries = len(dataset)
    correct_reliability = 0
    rouge_l_scores = []
    fluency_scores = []
    relevance_scores = []
    faithfulness_scores = []

    for item in dataset:
        print(f"\nEvaluating Query: {item['query_id']} - {item['query']}")
        
        # Convert JSON dicts to EvidencePassage objects
        evidence_list = [EvidencePassage(**e) for e in item['evidence']]
        
        # 1. Run the Pipeline
        result = pipeline.run(item['query'], evidence_list, target_language=item['target_language'])
        
        # 2. Reliability Accuracy
        if result.reliability.value == item['ground_truth_reliability']:
            correct_reliability += 1
            rel_match = "✅"
        else:
            rel_match = f"❌ (Expected {item['ground_truth_reliability']}, Got {result.reliability.value})"
            
        print(f"  Reliability Match: {rel_match}")

        # 3. ROUGE-L Calculation
        if HAS_ROUGE:
            scores = scorer.score(item['ground_truth_summary'], result.answer)
            rouge_l_f1 = scores['rougeL'].fmeasure
            rouge_l_scores.append(rouge_l_f1)
            print(f"  ROUGE-L F1 Score:  {rouge_l_f1:.3f}")

        # 4. LLM-as-a-Judge Evaluation
        sources_text = " ".join([e.text for e in evidence_list])
        judge_scores = llm_judge.evaluate(item['query'], result.answer, sources_text)
        
        if judge_scores['fluency'] > 0:
            fluency_scores.append(judge_scores['fluency'])
            relevance_scores.append(judge_scores['relevance'])
            faithfulness_scores.append(judge_scores['faithfulness'])
            print(f"  LLM Judge Scores:  Fluency: {judge_scores['fluency']}/5 | Relevance: {judge_scores['relevance']}/5 | Faithfulness: {judge_scores['faithfulness']}/5")

    # Final Aggregation
    print("\n" + "=" * 80)
    print(" FINAL AGGREGATE METRICS FOR BTP REPORT")
    print("=" * 80)
    print(f"Total Evaluated Queries: {total_queries}")
    print(f"Reliability Classification Accuracy: {(correct_reliability / total_queries) * 100:.1f}%")
    
    if HAS_ROUGE and rouge_l_scores:
        avg_rouge = sum(rouge_l_scores) / len(rouge_l_scores)
        print(f"Average ROUGE-L F1 Score:            {avg_rouge:.3f}")
        
    if fluency_scores:
        avg_fluency = sum(fluency_scores) / len(fluency_scores)
        avg_relevance = sum(relevance_scores) / len(relevance_scores)
        avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
        print(f"\nLLM-as-a-Judge Averages (out of 5.0):")
        print(f" - Fluency:      {avg_fluency:.2f}")
        print(f" - Relevance:    {avg_relevance:.2f}")
        print(f" - Faithfulness: {avg_faithfulness:.2f}")

if __name__ == "__main__":
    run_evaluation("task5_eval_dataset.json")
