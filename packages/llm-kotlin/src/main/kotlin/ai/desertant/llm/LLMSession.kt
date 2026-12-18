package ai.desertant.llm

import ai.desertant.core.NativeHandle
import ai.desertant.core.FfiReader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.withContext

/**
 * A multi-turn conversation on one model. Each turn appends to the KV cache, so a follow-up processes only its own
 * text. Opened with [LLM.session].
 *
 * ```kotlin
 * llm.session(instructions = "Answer in one short sentence.").use { chat ->
 *     chat.stream("What is the capital of France?").collect { print(it) }
 *     val followUp = chat.respond("What is its population?")
 * }
 * ```
 *
 * Turns on one session take their turn: a second [stream] starts when the first ends.
 */
class LLMSession internal constructor(
    handle: Long,
    private val native: LLMNativeApi,
    private val model: NativeHandle,
) : AutoCloseable {
    private val session = NativeHandle(handle, { LLMException("this session is closed") }, native::destroy)

    /** The next turn's reply to [prompt]. */
    suspend fun respond(prompt: String, options: LLMOptions = LLMOptions()): String = stream(prompt, options).join()

    /** The next turn's reply when the app supplies the whole conversation, which replaces the session's own. */
    suspend fun respond(messages: List<LLMMessage>, options: LLMOptions = LLMOptions()): String =
        stream(messages, options).join()

    /** [respond], as text pieces while the model writes them. Cancelling the collector ends the turn there. */
    fun stream(prompt: String, options: LLMOptions = LLMOptions()): Flow<String> =
        reply(native, model, session, promptPayload(prompt, null, options))

    /** [respond] to a whole conversation, as text pieces while the model writes them. */
    fun stream(messages: List<LLMMessage>, options: LLMOptions = LLMOptions()): Flow<String> =
        reply(native, model, session, messagesPayload(messages, options))

    // The figures below wait for a turn under way to finish, so they run on the IO dispatcher.

    /** The last turn's figures, or null before the first. */
    suspend fun lastGenerationStats(): LLMGenerationStats? =
        onIO { session.withHandle(native::sessionStats)?.let(LLMGenerationStats::read) }

    /** Tokens in the KV cache: the instructions and every turn so far. */
    suspend fun position(): Int = info().int()

    /** The most tokens the conversation holds. */
    suspend fun contextLength(): Int = info().run { int(); int() }

    /** Where the session runs. */
    suspend fun backend(): LLMBackend = info().run { int(); int(); LLMBackend.of(string()) }

    private suspend fun info() = onIO { FfiReader(checkNotNull(session.withHandle(native::sessionInfo))) }

    /** Forget every turn, keeping the instructions. Waits for a turn under way to finish. */
    suspend fun reset() = onIO { session.withHandle(native::sessionReset) }

    private suspend fun <T> onIO(block: () -> T): T = withContext(Dispatchers.IO) { block() }

    /** Release the session's KV cache. A turn under way goes on to its end. Calling this again is a no-op. */
    override fun close() = session.close()
}
