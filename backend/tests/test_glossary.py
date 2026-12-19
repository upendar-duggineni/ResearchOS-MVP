from app import retrieval_v4 as rv

ABBREV = ("6MWD, 6-minute walking distance; ABG, arterial blood gas analysis; ACEi, angiotensin-converting enzyme inhibitor; "
          "ARB, angiotensin receptor blocker; BNP, brain natriuretic peptide; BPA, balloon pulmonary angioplasty; "
          "CCB, calcium channel blocker; ERA, endothelin receptor antagonist")
CHAIN = "Guidelines \u00b7 Pulmonary hypertension \u00b7 Pulmonary arterial hypertension \u00b7 Connective tissue disease \u00b7 Endothelin receptor antagonists"
REAL = ("Initial combination therapy with an endothelin receptor antagonist and a phosphodiesterase type 5 inhibitor is "
        "recommended for low- and intermediate-risk patients with pulmonary arterial hypertension (Class I, level B).")


def test_lists_of_names_are_not_evidence():
    assert rv.is_glossary(ABBREV)
    assert rv.is_glossary("ERA Endothelin receptor antagonist")                      # abbreviation table row
    assert rv.is_glossary("6.3.3.1. Calcium channel blockers ........................ 3663")   # contents line
    assert rv.is_glossary(CHAIN)                                                      # heading chain


def test_real_findings_are_kept():
    assert not rv.is_glossary(REAL)
    assert not rv.is_glossary("Ambrisentan 5-10 mg once daily")
    assert not rv.is_glossary("ERA Ambrisentan")                                      # one word after the abbreviation
    assert not rv.is_glossary("Sotatercept reduced PVR by 235 dyn.s/cm5; adverse events were epistaxis, telangiectasia, and bleeding.")
    assert not rv.is_glossary("")


def test_noise_filter_uses_it_for_every_kind():
    assert rv.is_noise({"kind": "scientific_table_row", "text": "ERA Endothelin receptor antagonist"})
    assert rv.is_noise({"kind": "scientific_prose", "text": ABBREV})
    assert not rv.is_noise({"kind": "scientific_prose", "text": REAL})


def test_a_figure_caption_with_a_trailing_abbreviation_list_is_kept():
    caption = ("Figure 9 Evidence-based treatment algorithm for patients with pulmonary arterial hypertension. "
               "ERA, endothelin receptor antagonist; PDE5i, phosphodiesterase 5 inhibitor; CCB, calcium channel blocker; "
               "sGC, soluble guanylate cyclase; PCA, prostacyclin analogue")
    assert not rv.is_glossary(caption)
