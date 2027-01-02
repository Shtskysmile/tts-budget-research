from tts_budget.parsing import answers_equivalent, extract_answer, extract_boxed_continuation, extract_explicit_answer


def test_arc_c_prefers_last_boxed_option():
    text = r"Option A is incorrect; final answer: \boxed{(\text{C})}"
    assert extract_answer(text, "arc_c") == "C"
    assert extract_explicit_answer(text, "arc_c") == "C"


def test_arc_c_last_explicit_phrase_and_bold_option():
    text = "Option A is wrong. Therefore, the answer is **C**"
    assert extract_answer(text, "arc_c") == "C"
    assert extract_explicit_answer(text, "arc_c") == "C"
    assert extract_explicit_answer("Answer B; correct answer = E!", "arc_c") == "E"


def test_arc_c_last_line_fallback_and_continuation():
    assert extract_answer("Distractor (A)\n(E)", "arc_c") == "E"
    assert extract_boxed_continuation("C}", "arc_c") == "C"


def test_arc_c_standalone_answer_letters_and_adverbs():
    assert extract_answer("The answer is definitely B", "arc_c") == "B"
    assert extract_explicit_answer("The answer is definitely B", "arc_c") == "B"
    assert extract_answer("The answer could be D", "arc_c") == "D"
    assert extract_explicit_answer("The answer could be D", "arc_c") == "D"

def test_arc_c_rejects_negated_option_and_lowercase_article():
    assert extract_explicit_answer("Option A is wrong.", "arc_c") == ""
    assert extract_explicit_answer("Option A is not.", "arc_c") == ""
    assert extract_answer("I have a hypothesis", "arc_c") == ""

def test_arc_think_negation_case_and_continuation_regressions():
    assert extract_explicit_answer("The answer is a type of rock.", "arc_c") == ""
    assert extract_explicit_answer("Answer: (B) is wrong.", "arc_c") == ""
    assert extract_explicit_answer("The answer is **(C)**", "arc_c") == "C"
    assert extract_boxed_continuation("Choice D}", "arc_c") == "D"
    assert extract_explicit_answer(r"<think>Maybe \boxed{7}</think>") == ""

def test_incomplete_math_explicit_answer_is_rejected():
    assert extract_explicit_answer("Final answer:") == ""
    assert extract_explicit_answer("Final answer is") == ""


def test_math_phrase_separator_and_arc_negation_regressions():
    assert extract_answer("The answer is 42.") == "42"
    assert extract_explicit_answer("The answer is 42.") == "42"
    assert extract_answer("Therefore, the answer is 42.") == "42"
    assert extract_explicit_answer("Therefore, the answer is 42.") == "42"
    assert extract_answer("The final answer is 42.") == "42"
    assert extract_explicit_answer("The final answer is 42.") == "42"
    assert extract_answer(r"Answer: \text{B} is wrong.", "arc_c") == ""
    assert extract_explicit_answer(r"Answer: \text{B} is wrong.", "arc_c") == ""
    assert extract_answer("Answer: (B) is wrong.", "arc_c") == ""
    assert extract_explicit_answer("Answer: (B) is wrong.", "arc_c") == ""


def test_gsm8k_thousands_separator_normalization():
    assert answers_equivalent(r"\boxed{1,234}", "#### 1,234", "gsm8k")
    assert answers_equivalent(r"\boxed{1,234.00}", "#### 1234", "gsm8k")
    assert answers_equivalent(r"\boxed{1,000,000}", "#### 1000000", "gsm8k")
    assert extract_answer(r"\boxed{(1, 2)}") == "(1,2)"
    assert extract_answer(r"\boxed{(1,23)}") == "(1,23)"


def test_extract_boxed_continuation_requires_closing_brace():
    assert extract_boxed_continuation("C}", "arc_c") == "C"
    assert extract_boxed_continuation("42}", "math") == "42"
    assert extract_boxed_continuation(r"\frac{1}{2}}", "math") == "(1)/(2)"
    assert extract_boxed_continuation("Let us compute") == ""
    assert extract_boxed_continuation(r"\frac{1}{2") == ""


def test_arc_c_position_ordered_candidates_and_dollar_option():
    assert extract_explicit_answer(r"\boxed{B} is wrong. Final answer: C", "arc_c") == "C"
    assert extract_answer(r"\boxed{B} is wrong. Final answer: C", "arc_c") == "C"
    assert extract_explicit_answer("Answer: B. Final answer: $C$", "arc_c") == "C"
    assert extract_answer("Answer: B. Final answer: $C$", "arc_c") == "C"


def test_arc_c_negation_tail_no_exponential_backtracking():
    import time
    t0 = time.perf_counter()
    assert extract_explicit_answer(r"\boxed{B}" + "*" * 100, "arc_c") == "B"
    assert extract_explicit_answer("Answer: B" + "*" * 100, "arc_c") == "B"
    assert (time.perf_counter() - t0) < 0.2


def test_thousands_comma_only_for_standalone_numeric_scalars():
    assert extract_answer(r"\boxed{1,234}") == "1234"
    assert extract_answer(r"\boxed{1,234.00}") == "1234.00"
    assert extract_answer(r"\boxed{(1,234)}") == "(1,234)"
    assert answers_equivalent(r"\boxed{(1,234)}", r"\boxed{(1, 234)}")


def test_arc_c_incorrect_answer_and_is_colon():
    assert extract_explicit_answer("Answer: B. Final answer is: C", "arc_c") == "C"
    assert extract_explicit_answer("The correct answer is A. The incorrect answer is B.", "arc_c") == "A"
    assert extract_explicit_answer("The incorrect answer is B.", "arc_c") == ""
    assert extract_explicit_answer("The wrong answer is D.", "arc_c") == ""
    assert extract_explicit_answer("The false answer is E.", "arc_c") == ""


def test_extract_boxed_continuation_strict_arc_c():
    assert extract_boxed_continuation("C}", "arc_c") == "C"
    assert extract_boxed_continuation("(C)}", "arc_c") == "C"
    assert extract_boxed_continuation(r"\text{C}}", "arc_c") == "C"
    assert extract_boxed_continuation("A type of rock", "arc_c") == ""
    assert extract_boxed_continuation("A type of rock}", "arc_c") == ""
    assert extract_boxed_continuation("B is wrong}", "arc_c") == ""
    assert extract_boxed_continuation("C", "arc_c") == ""
