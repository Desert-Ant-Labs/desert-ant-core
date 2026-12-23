package ai.desertant.llm

import ai.desertant.core.FfiReader
import ai.desertant.core.FfiWriter

/** An LLM couldn't do what was asked. The subclasses name the causes a caller can act on. */
open class LLMException(message: String) : Exception(message) {
    internal companion object {
        /** The native failure payload: a u32 kind, then the message. */
        fun read(bytes: ByteArray): LLMException {
            val r = FfiReader(bytes)
            val kind = r.int()
            val message = r.string()
            return when (kind) {
                1 -> LLMCancelledException(message)
                2 -> LLMInvalidInputException(message)
                3 -> LLMLoadException(message)
                4 -> LLMIncompatibleHardwareException(message)
                5 -> LLMUnsupportedBackendException(message)
                6 -> LLMMissingTokenizerException(message)
                7 -> LLMModelUnavailableException(message)
                8 -> LLMDownloadException(message)
                else -> LLMException(message)
            }
        }
    }
}

/** The request can't be run, such as an empty prompt or a role the chat template doesn't know. */
class LLMInvalidInputException(message: String) : LLMException(message)

/** The file isn't a model this SDK runs, or it couldn't be read. */
class LLMLoadException(message: String) : LLMException(message)

/** The model doesn't fit this device: its memory, its free storage, or the backend asked for. */
class LLMIncompatibleHardwareException(message: String) : LLMException(message)

/** The backend asked for isn't available on this device, or doesn't run this model. */
class LLMUnsupportedBackendException(message: String) : LLMException(message)

/** No tokenizer was found in the model file or beside it. */
class LLMMissingTokenizerException(message: String) : LLMException(message)

/** The model version this SDK uses isn't available to download. */
class LLMModelUnavailableException(message: String) : LLMException(message)

/** The model couldn't be downloaded: no network, or the server failed. Try again later. */
class LLMDownloadException(message: String) : LLMException(message)

/** The operation was cancelled natively. A cancelled coroutine sees `CancellationException` instead. */
class LLMCancelledException(message: String) : LLMException(message)

/** Where a model runs. */
enum class LLMBackend(internal val raw: String) {
    CPU("cpu"),
    VULKAN("vulkan"),
    METAL("metal"),
    CUDA("cuda"),
    ;

    internal companion object {
        fun of(raw: String): LLMBackend = entries.firstOrNull { it.raw == raw } ?: CPU
    }
}

/**
 * Where a model may run. [AUTO] runs the CPU kernels on Android; [VULKAN] and [GPU] opt in to the device's GPU, which
 * no Android device has been tested on for LLMs.
 */
enum class LLMBackendPreference(internal val raw: String) {
    AUTO("auto"),
    CPU("cpu"),
    GPU("gpu"),
    VULKAN("vulkan"),
}

/** One turn of a conversation. */
data class LLMMessage(val role: Role, val content: String) {
    enum class Role(internal val raw: String) { SYSTEM("system"), USER("user"), ASSISTANT("assistant") }

    companion object {
        fun system(content: String) = LLMMessage(Role.SYSTEM, content)
        fun user(content: String) = LLMMessage(Role.USER, content)
        fun assistant(content: String) = LLMMessage(Role.ASSISTANT, content)
    }
}

/**
 * How a reply is generated. The defaults decode greedily: the same prompt gives the same reply on the same model and
 * device. A [temperature] above 0 samples from the [topK] most likely tokens within [topP], from [seed].
 *
 * @param thinking whether a model that reasons (Qwen3.5, Gemma 4) writes its reasoning first; null leaves it to the
 *   model. [LLMThinkingParser.split] separates the reasoning from the answer.
 * @param speculative whether a model with a draft drafts tokens ahead and checks them in one pass. With a Silver file
 *   a drafted reply can differ from plain decoding; the same settings on the same device always give the same reply.
 */
data class LLMOptions(
    val maxTokens: Int = 256,
    val temperature: Float = 0f,
    val topP: Float = 0.95f,
    val topK: Int = 40,
    val seed: Long = 0,
    val thinking: Boolean? = null,
    val speculative: Boolean = true,
) {
    init {
        require(maxTokens >= 0) { "maxTokens must be non-negative" }
    }

    internal fun write(w: FfiWriter): FfiWriter = w
        .int(maxTokens)
        .double(temperature.toDouble())
        .double(topP.toDouble())
        .int(topK)
        .int((seed ushr 32).toInt())
        .int(seed.toInt())
        .int(when (thinking) { null -> 0; false -> 1; true -> 2 })
        .int(if (speculative) 1 else 0)
}

/** Bytes of a model download so far, and in all (0 while unknown). */
data class LLMDownloadProgress(val completedBytes: Long, val totalBytes: Long) {
    val fraction: Double
        get() = if (totalBytes > 0) minOf(1.0, completedBytes.toDouble() / totalBytes) else if (completedBytes > 0) 1.0 else 0.0
}

/** Whether a model fits this device, and where it would run. */
sealed class LLMCompatibility {
    data class Supported(val backend: LLMBackend) : LLMCompatibility()
    data class Unsupported(val reason: String) : LLMCompatibility()

    val isSupported: Boolean get() = this is Supported

    internal companion object {
        fun read(bytes: ByteArray): LLMCompatibility {
            val r = FfiReader(bytes)
            val supported = r.int() != 0
            val text = r.string()
            return if (supported) Supported(LLMBackend.of(text)) else Unsupported(text)
        }
    }
}

/**
 * A loaded model's shape and where it runs.
 *
 * @param defaultContext the KV-cache window a session opens with when none is given: 8,192 tokens for Gemma 4 and
 *   Qwen3.5 on Android and 4,096 for Ministral 3, or the model's maximum when that is smaller.
 * @param note why the default context is smaller than usual, or the model runs somewhere other than asked; null when
 *   neither happened.
 */
data class LLMModelInfo(
    val family: String,
    val vocab: Int,
    val layers: Int,
    val width: Int,
    val maxPositions: Int,
    val backend: LLMBackend,
    val defaultContext: Int,
    val note: String?,
) {
    internal companion object {
        fun read(bytes: ByteArray): LLMModelInfo {
            val r = FfiReader(bytes)
            val family = r.string()
            val vocab = r.int()
            val layers = r.int()
            val width = r.int()
            val maxPositions = r.int()
            val backend = LLMBackend.of(r.string())
            val defaultContext = r.int()
            val hasNote = r.int() != 0
            val note = r.string()
            return LLMModelInfo(family, vocab, layers, width, maxPositions, backend, defaultContext, note.takeIf { hasNote })
        }
    }
}

/** A reply's figures: its prompt and generated tokens, and how long each phase took. */
data class LLMGenerationStats(
    val promptTokens: Int,
    val generatedTokens: Int,
    val prefillSeconds: Double,
    val decodeSeconds: Double,
    /** Whether speculative decoding ran. */
    val usedSpeculation: Boolean,
    val draftedTokens: Int,
    val acceptedDraftTokens: Int,
) {
    val timeToFirstToken: Double get() = prefillSeconds
    val prefillTokensPerSecond: Double get() = if (prefillSeconds > 0) promptTokens / prefillSeconds else 0.0
    val tokensPerSecond: Double get() = if (decodeSeconds > 0) generatedTokens / decodeSeconds else 0.0

    internal companion object {
        fun read(bytes: ByteArray): LLMGenerationStats {
            val r = FfiReader(bytes)
            return LLMGenerationStats(r.int(), r.int(), r.double(), r.double(), r.int() != 0, r.int(), r.int())
        }
    }
}

/** A reply split into the model's reasoning, when it wrote any, and its answer. */
data class LLMThinkingOutput(val thought: String?, val answer: String)

/** Separates a reasoning model's thinking block (`<think>...</think>` and Gemma 4's channel) from its answer. */
object LLMThinkingParser {
    fun split(text: String): LLMThinkingOutput {
        LLMNative.ensureLoaded()
        val r = FfiReader(LLMNative.splitThinking(text.utf8()) ?: return LLMThinkingOutput(null, text))
        val hasThought = r.int() != 0
        val thought = r.string()
        return LLMThinkingOutput(thought.takeIf { hasThought }, r.string())
    }
}

/**
 * One of the curated open-weight models, which [LLM.load] downloads on first use. Each model comes in two editions:
 * Silver, which the plain names load, and Standard (4-bit NL4).
 */
class LLMDescriptor private constructor(
    /** The catalog id, such as `gemma4-e2b-silver`. */
    val id: String,
) {
    private val facts by lazy {
        LLMNative.ensureLoaded()
        Facts.read(checkNotNull(LLMNative.descriptorInfo(id.utf8())) { "no curated LLM has the id $id" })
    }

    internal data class Facts(
        val displayName: String,
        val family: String,
        val bytes: Long,
        val minimumMemory: Long,
        val diffusion: Boolean,
        val supportsVision: Boolean,
    ) {
        internal companion object {
            fun read(bytes: ByteArray): Facts {
                val r = FfiReader(bytes)
                return Facts(
                    r.string(),
                    r.string(),
                    r.double().toLong(),
                    r.double().toLong(),
                    r.int() != 0,
                    r.int() != 0,
                )
            }
        }
    }

    val displayName: String get() = facts.displayName
    val family: String get() = facts.family

    /** The download, in bytes. */
    val approximateBytes: Long get() = facts.bytes

    /** The least memory a device needs to run the model, in bytes. */
    val minimumMemoryBytes: Long get() = facts.minimumMemory
    val isDiffusion: Boolean get() = facts.diffusion

    /** Whether the pinned model file embeds a vision encoder for image inputs. */
    val supportsVision: Boolean get() = facts.supportsVision

    override fun equals(other: Any?) = other is LLMDescriptor && other.id == id
    override fun hashCode() = id.hashCode()
    override fun toString() = id

    companion object {
        @JvmField val gemma4E2BSilver = LLMDescriptor("gemma4-e2b-silver")
        @JvmField val gemma4E4BSilver = LLMDescriptor("gemma4-e4b-silver")
        @JvmField val ministral3_3BSilver = LLMDescriptor("ministral3-3b-silver")
        @JvmField val qwen35_4BSilver = LLMDescriptor("qwen35-4b-silver")
        @JvmField val qwen35_9BSilver = LLMDescriptor("qwen35-9b-silver")
        @JvmField val inkling2MiniSilver = LLMDescriptor("inkling-2-mini-silver")
        @JvmField val diffusionGemma26BSilver = LLMDescriptor("diffusion-gemma-26b-silver")
        @JvmField val qwen4_35B_A3BSilver = LLMDescriptor("qwen4-35b-a3b-silver")
        @JvmField val museGlimmer15Silver = LLMDescriptor("muse-glimmer-15-silver")

        @JvmField val gemma4E2BStandard = LLMDescriptor("gemma4-e2b-nl4")
        @JvmField val gemma4E4BStandard = LLMDescriptor("gemma4-e4b-nl4")
        @JvmField val ministral3_3BStandard = LLMDescriptor("ministral3-3b-nl4")
        @JvmField val qwen35_4BStandard = LLMDescriptor("qwen35-4b-nl4")
        @JvmField val qwen35_9BStandard = LLMDescriptor("qwen35-9b-nl4")
        @JvmField val inkling2MiniStandard = LLMDescriptor("inkling-2-mini")
        @JvmField val diffusionGemma26BStandard = LLMDescriptor("diffusion-gemma-26b-nl4")
        @JvmField val qwen4_35B_A3BStandard = LLMDescriptor("qwen4-35b-a3b-nl4")
        @JvmField val museGlimmer15Standard = LLMDescriptor("muse-glimmer-15")

        // The names without an edition load Silver, as in the Swift SDK.
        @JvmField val gemma4E2B = gemma4E2BSilver
        @JvmField val gemma4E4B = gemma4E4BSilver
        @JvmField val ministral3_3B = ministral3_3BSilver
        @JvmField val qwen35_4B = qwen35_4BSilver
        @JvmField val qwen35_9B = qwen35_9BSilver
        @JvmField val inkling2Mini = inkling2MiniSilver
        @JvmField val diffusionGemma26B = diffusionGemma26BSilver
        @JvmField val qwen4_35B_A3B = qwen4_35B_A3BSilver
        @JvmField val museGlimmer15 = museGlimmer15Silver

        /** The Silver edition of each model, in the order of [standard]. */
        @JvmField val silver: List<LLMDescriptor> = listOf(
            gemma4E2BSilver, gemma4E4BSilver, ministral3_3BSilver, qwen35_4BSilver, qwen35_9BSilver,
            inkling2MiniSilver, diffusionGemma26BSilver, qwen4_35B_A3BSilver, museGlimmer15Silver,
        )

        /** The Standard edition of each model, in the order of [silver]. */
        @JvmField val standard: List<LLMDescriptor> = listOf(
            gemma4E2BStandard, gemma4E4BStandard, ministral3_3BStandard, qwen35_4BStandard, qwen35_9BStandard,
            inkling2MiniStandard, diffusionGemma26BStandard, qwen4_35B_A3BStandard, museGlimmer15Standard,
        )

        /** The default edition of each curated model, Silver. */
        @JvmField val curated: List<LLMDescriptor> = silver
    }
}
