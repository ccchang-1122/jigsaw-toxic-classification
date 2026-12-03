import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from scripts.phase25a_fit import selected_indices
from src.phase25a.features import char_source, occurrence_categories, token_positions, transform


def test_removals_preserve_symbol_boundaries_and_whitespace_alias():
    text = "HEllo—2026\t\tNo!!!! α٢"
    assert transform("C-NO-PUNCT", "x-y") == "x y"
    assert transform("C-NO-DIGIT", "x٢y") == "x y"
    assert transform("C-NO-REPEAT", text) == "HEllo—2026\t\tNo!! α٢"
    assert transform("C-ALPHA-ONLY", "Café-1X") == "Caf   X"
    vec = CountVectorizer(analyzer="char", ngram_range=(3,5), lowercase=False)
    assert vec.build_analyzer()(text) == vec.build_analyzer()(transform("C-NORMALIZE-SPACE", text))
    assert char_source("a\tb") == "a\tb"


def test_actual_positions_change_category_for_same_feature():
    text = "cat cats scatter catz hot dog!"
    spans, indices = token_positions(text)
    assert occurrence_categories("cat", 0, spans, indices) == ["complete_word"]
    assert occurrence_categories("cat", text.index("cats"), spans, indices) == ["within_word"]
    assert occurrence_categories("t d", text.index("t d"), spans, indices) == ["cross_word"]
    assert occurrence_categories("cat ", 0, spans, indices) == ["word_boundary"]


def test_shared_counts_select_exact_same_capped_features_including_ties():
    train = ["Abcd !! AB", "Abcd   xx", "AB  !!xx", "HH  xx", "Abcd  HH"]
    uncapped = CountVectorizer(analyzer="char", ngram_range=(3,5), min_df=1, lowercase=False, dtype=np.float64)
    matrix = uncapped.fit_transform(train)
    for limit in (5,17):
        for minimum in (1,2):
            independent = CountVectorizer(analyzer="char", ngram_range=(3,5), min_df=minimum, max_features=limit,
                                          lowercase=False, dtype=np.float64).fit(train)
            from_shared_counts = uncapped.get_feature_names_out()[selected_indices(matrix,minimum,limit)]
            np.testing.assert_array_equal(from_shared_counts, independent.get_feature_names_out())
