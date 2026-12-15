package ai.desertant.tongue

// The golden vectors are the cross-platform contract. The Python reference and
// the Swift core replay the same files, here through the Android build of that
// core, where the regex and the Unicode normalizer are Android's own. The
// hashing vectors are replayed by the Swift tests alone.
//
// No test framework here: androidtest compiles this file and brings its own runner.

/** Where a run gets its models: each suite loads them with its own Context. */
class TongueModels(
    val bundled: () -> Tongue,
    val of: (metadataJson: String, weightBytes: ByteArray) -> Tongue,
)

private var failures = 0
private var resourceReader: ((String) -> String)? = null
private lateinit var models: TongueModels

private fun check(condition: Boolean, message: () -> String) {
    if (!condition) { failures++; println("  FAIL ${message()}") }
}

/** Minimal reader for the flat vector documents. */
private object Vectors {
    fun read(name: String): String =
        resourceReader?.invoke(name) ?: Vectors::class.java.classLoader?.getResourceAsStream(name)?.use {
            it.readBytes().toString(Charsets.UTF_8)
        } ?: error("$name missing from test resources")

    /** Objects inside the top-level array named [key]. */
    fun objects(json: String, key: String): List<String> {
        val start = json.indexOf("\"$key\"")
        if (start < 0) return emptyList()
        val open = json.indexOf('[', start)
        var depth = 0
        var index = open
        val out = mutableListOf<String>()
        var objectStart = -1
        while (index < json.length) {
            when (json[index]) {
                '[' -> depth++
                ']' -> { depth--; if (depth == 0) return out }
                '{' -> if (objectStart < 0) objectStart = index
                '}' -> if (objectStart >= 0) { out.add(json.substring(objectStart, index + 1)); objectStart = -1 }
            }
            index++
        }
        return out
    }

    fun string(obj: String, key: String): String? =
        Regex("\"$key\"\\s*:\\s*\"((?:[^\"\\\\]|\\\\.)*)\"").find(obj)?.groupValues?.get(1)?.let(::unescape)

    fun number(obj: String, key: String): Long? =
        Regex("\"$key\"\\s*:\\s*(-?\\d+)").find(obj)?.groupValues?.get(1)?.toLongOrNull()

    fun doubles(obj: String, key: String): List<Double> =
        Regex("\"$key\"\\s*:\\s*\\[([^\\]]*)\\]").find(obj)?.groupValues?.get(1)
            ?.split(",")?.mapNotNull { it.trim().toDoubleOrNull() } ?: emptyList()

    fun strings(obj: String, key: String): List<String>? =
        Regex("\"$key\"\\s*:\\s*\\[(.*?)]", RegexOption.DOT_MATCHES_ALL).find(obj)?.groupValues?.get(1)
            ?.let { body -> Regex("\"(.*?)\"").findAll(body).map { it.groupValues[1] }.toList() }

    fun hasNullOrMissing(obj: String, key: String): Boolean =
        string(obj, key) == null

    private fun unescape(raw: String): String {
        val out = StringBuilder(raw.length)
        var index = 0
        while (index < raw.length) {
            val char = raw[index]
            if (char != '\\') { out.append(char); index++; continue }
            when (val escape = raw[index + 1]) {
                'u' -> { out.append(raw.substring(index + 2, index + 6).toInt(16).toChar()); index += 6 }
                'n' -> { out.append('\n'); index += 2 }
                't' -> { out.append('\t'); index += 2 }
                'r' -> { out.append('\r'); index += 2 }
                else -> { out.append(escape); index += 2 }
            }
        }
        return out.toString()
    }
}

private fun testNormalizer() {
    val tongue = models.bundled()
    val json = Vectors.read("normalize_vectors.json")
    val cases = Vectors.objects(json, "cases")
    check(cases.isNotEmpty()) { "no normalizer cases loaded" }
    for (case in cases) {
        val input = Vectors.string(case, "input") ?: ""
        val expected = Vectors.string(case, "output") ?: ""
        val actual = tongue.detect(input).normalized
        check(actual == expected) { "normalize(${input.quoted()}) = ${actual.quoted()}, expected ${expected.quoted()}" }
    }
    // The cap counts code points, matching Python's slice.
    val maxCharacters = (Vectors.number(json, "max_chars") ?: 0).toInt()
    val truncated = tongue.detect("é".repeat(maxCharacters + 50)).normalized
    check(maxCharacters > 0 && truncated.codePointCount(0, truncated.length) == maxCharacters) {
        "code-point truncation: got ${truncated.codePointCount(0, truncated.length)}"
    }
    println("normalizer: ${cases.size} cases")
}

private fun testRouter() {
    val tongue = models.bundled()
    val cases = Vectors.objects(Vectors.read("script_vectors.json"), "cases")
    check(cases.isNotEmpty()) { "no router cases loaded" }
    for (case in cases) {
        val input = Vectors.string(case, "input") ?: ""
        val detection = tongue.detect(input)
        Vectors.string(case, "normalized")?.let { expected ->
            check(detection.normalized == expected) { "normalization before routing ${input.quoted()}" }
        }
        val route = detection.route
        check(route.verdict.name.lowercase() == Vectors.string(case, "verdict")) {
            "verdict for ${input.quoted()}: ${route.verdict.name.lowercase()} vs ${Vectors.string(case, "verdict")}"
        }
        check(route.candidates == (Vectors.strings(case, "candidates") ?: emptyList<String>())) {
            "candidates for ${input.quoted()}: ${route.candidates}"
        }
        val expectedScript = Vectors.string(case, "script")
        check(route.script == expectedScript) {
            "script for ${input.quoted()}: ${route.script} vs $expectedScript"
        }
    }
    println("router: ${cases.size} cases")
}

private fun testDetection() {
    val tongue = models.bundled()
    val expectations = listOf(
        "je voudrais un café au lait" to "fr",
        "kann ich das haben" to "de",
        "muchas gracias por la ayuda" to "es",
        "привет как твои дела" to "ru",
        "안녕하세요 만나서 반갑습니다" to "ko",
        "こんにちは、お元気ですか" to "ja",
        "مرحبا كيف حالك اليوم" to "ar",
        "ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ" to "chr",
        "the garage sale is on saturday morning" to "en",
    )
    for ((text, expected) in expectations) {
        val actual = tongue.detect(text).language
        check(actual == expected) { "detect(${text.quoted()}) = $actual, expected $expected" }
    }
    // Equally Italian and Spanish; presenting one would be a lie.
    val tie = tongue.detect("la casa")
    check(tie.isTooCloseToCall) { "'la casa' should be too close to call" }
    val controlled = models.of(
        """{"labels":["en","fr"],"num_buckets":1,"dim":1,"ngram_orders":[1],"embed_scale":1,"latin_labels":["en","fr"]}""",
        ByteArray(17),
    )
    val topOne = controlled.detect("this input is long enough", topK = 1)
    check(topOne.candidates.size == 1) { "topK 1 should return one candidate" }
    check(topOne.reliability == Reliability.TENTATIVE) {
        "topK 1 should retain the runner-up for reliability"
    }
    check(topOne.isTooCloseToCall) { "topK 1 should retain the runner-up for tie status" }
    // The flag is a value on Detection, so it survives being carried around:
    // rebuilding the candidate list must not quietly turn a tie into a verdict.
    check(topOne.copy(normalized = "copied").isTooCloseToCall) {
        "copy should keep the tie status"
    }
    val rebuilt = topOne.copy(candidates = topOne.candidates.toList())
    check(rebuilt.isTooCloseToCall) { "rebuilding the candidate list should keep the tie status" }
    check(topOne == rebuilt) { "a rebuilt candidate list should leave the detection equal" }
    // Reads as Welsh to any character model. The point is that it says so.
    check(tongue.detect("hi i am").reliability == Reliability.TENTATIVE) {
        "'hi i am' should be tentative"
    }
    check(tongue.detect("   ").reliability == Reliability.EMPTY) { "blank input should be empty" }
    println("detection: ${expectations.size} languages + abstention behaviour")
    testDetectionVectors(tongue)
}

/**
 * Replays detection_vectors.json: the head's output.
 *
 * Generated by scripts/gen_detection_vectors.py, a second implementation of the
 * documented arithmetic reading the shipped weights. Probabilities carry a tolerance because exp() differs in the last bits
 * between libms; the discrete fields are exact.
 */
private fun testDetectionVectors(tongue: Tongue) {
    val json = Vectors.read("detection_vectors.json")
    val tolerance = (Vectors.string(json, "tolerance") ?: "0.000001").toDouble()
    val cases = Vectors.objects(json, "cases")
    check(cases.isNotEmpty()) { "no detection cases loaded" }

    for (case in cases) {
        val input = Vectors.string(case, "input") ?: error("case without input")
        val detection = tongue.detect(input)
        check(detection.normalized == Vectors.string(case, "normalized")) {
            "detect(${input.quoted()}).normalized = ${detection.normalized.quoted()}"
        }
        check(detection.language == Vectors.string(case, "language")) {
            "detect(${input.quoted()}) = ${detection.language}, expected ${Vectors.string(case, "language")}"
        }
        check(detection.reliability.name.lowercase() == Vectors.string(case, "reliability")) {
            "detect(${input.quoted()}).reliability = ${detection.reliability}"
        }
        check(detection.isTooCloseToCall == (case.contains("\"isTooCloseToCall\": true"))) {
            "detect(${input.quoted()}).isTooCloseToCall = ${detection.isTooCloseToCall}"
        }
        val languages = Vectors.strings(case, "candidateLanguages") ?: emptyList()
        val probabilities = Vectors.doubles(case, "candidateProbabilities")
        check(detection.candidates.size == languages.size) {
            "detect(${input.quoted()}) returned ${detection.candidates.size} candidates, expected ${languages.size}"
        }
        languages.forEachIndexed { index, language ->
            val candidate = detection.candidates[index]
            check(candidate.language == language) {
                "detect(${input.quoted()}) candidate $index = ${candidate.language}, expected $language"
            }
            val delta = kotlin.math.abs(candidate.probability - probabilities[index])
            check(delta <= tolerance) {
                "detect(${input.quoted()}) probability $index off by $delta (tolerance $tolerance)"
            }
        }
    }
    println("detection vectors: ${cases.size} cases")
}

private fun String.quoted() = "\"" + replace("\n", "\\n") + "\""

fun runGoldenVectors(tongues: TongueModels, readResource: ((String) -> String)? = null) {
    failures = 0
    resourceReader = readResource
    models = tongues
    println("tongue-kotlin golden vectors")
    testNormalizer()
    testRouter()
    testDetection()
    if (failures > 0) {
        println("\n$failures FAILURES")
        error("$failures golden vector failures")
    }
    println("\nall checks passed")
}
