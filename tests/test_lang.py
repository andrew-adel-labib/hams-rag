from hams_rag.text.lang import detect_language


def test_pure_languages():
    assert detect_language("ما هي سياسة الاسترجاع؟").primary == "ar"
    assert detect_language("What is the SLA?").primary == "en"


def test_code_switched_arabic_primary():
    info = detect_language("أبغى أعرف الـ pricing حق الباقة المؤسسية")
    assert info.primary == "ar" and info.code_switched and info.bucket == "mixed"


def test_explicit_language_request_overrides():
    assert detect_language("كم رسوم التركيب؟ جاوبني بالإنجليزي").response_language == "en"
    assert detect_language("Explain the warranty policy, answer in Arabic").response_language == "ar"
    assert detect_language("What does the English contract say?").requested is None


def test_no_letters_uses_default():
    assert detect_language("١٤٥", default="ar").primary == "ar"
