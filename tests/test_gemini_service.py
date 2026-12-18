import unittest
from unittest.mock import patch

from services.gemini_service import run_adaptive_interview_turn


class AdaptiveInterviewPromptTests(unittest.TestCase):
    @patch("services.gemini_service._generate_json")
    def test_prompt_is_compact_and_requests_brief_feedback(self, generate_json):
        generate_json.return_value = {
            "answer_score": 45,
            "contextual_score": 50,
            "evaluation_note": "You did not explain how retries avoid duplicate writes.",
            "question_strategy": "probe",
            "next_question": "How would you prevent duplicate writes during a retry?",
            "is_complete": False,
        }
        history = [{"answer": f"answer-{index}"} for index in range(4)]

        result = run_adaptive_interview_turn(
            job_description="Role description",
            resume_summary="Resume summary",
            chat_history=history,
            last_answer="The latest response",
        )

        prompt, instruction = generate_json.call_args.args
        self.assertIn("answer-1", prompt)
        self.assertIn("answer-3", prompt)
        self.assertNotIn("answer-0", prompt)
        self.assertIn("one brief sentence", instruction)
        self.assertIn("one direct question under 20 words", instruction)
        self.assertEqual(
            result["evaluation_note"],
            "You did not explain how retries avoid duplicate writes.",
        )
        self.assertEqual(
            result["next_question"],
            "How would you prevent duplicate writes during a retry?",
        )

    @patch("services.gemini_service._generate_json")
    def test_sixth_turn_always_returns_a_closing(self, generate_json):
        generate_json.return_value = {
            "answer_score": 80,
            "contextual_score": 85,
            "evaluation_note": "You explained the trade-off clearly.",
            "question_strategy": "progress",
            "next_question": "What would you optimize next?",
            "is_complete": False,
        }

        result = run_adaptive_interview_turn(
            job_description="Role description",
            resume_summary="Resume summary",
            chat_history=[{"answer": f"answer-{index}"} for index in range(5)],
            last_answer="Final response",
        )

        self.assertTrue(result["is_complete"])
        self.assertEqual(
            result["next_question"],
            "Thank you for your time. The interview is complete.",
        )


if __name__ == "__main__":
    unittest.main()
