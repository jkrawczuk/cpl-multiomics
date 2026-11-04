"""Display labels only; modality identities remain dataset-defined."""
_LABELS = {
    "pl": {"mrna":"mRNA", "methylation":"Metylacja", "mirna":"miRNA",
           "early_all":"Wczesna integracja", "best_single":"Omika wybrana w treningu",
           "late_majority":"Późna: większość", "late_margin":"Późna: marginesy",
           "late_learned":"Późna: wagi OOF"},
    "en": {"mrna":"mRNA", "methylation":"Methylation", "mirna":"miRNA",
           "early_all":"Concatenation", "best_single":"Training-selected omics",
           "late_majority":"Late: majority", "late_margin":"Late: margins",
           "late_learned":"Late: OOF weights"},
}


def view_label(name, language="en", *, concatenation=False):
    if language not in _LABELS:
        raise ValueError(f"Unsupported display language: {language}")
    if name=="early_all" and concatenation:
        return "Konkatenacja" if language=="pl" else "Concatenation"
    if name in _LABELS[language]:
        return _LABELS[language][name]
    escapes = {"\\":r"\textbackslash{}", "_":r"\_", "&":r"\&", "%":r"\%",
               "$":r"\$", "#":r"\#", "{":r"\{", "}":r"\}", "~":r"\textasciitilde{}", "^":r"\textasciicircum{}"}
    return "".join(escapes.get(character,character) for character in name)
