package ai.desertant.llm

import ai.desertant.androidtest.assertRecordsWhereItRan
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * With `llmModelPath`, an `.antk` file pushed to the device (its tokenizer.json beside it), the model also generates:
 *
 *   adb push gemma4-e2b-silver.antk tokenizer.json /sdcard/Android/data/ai.desertant.llm.test/files/
 *   adb shell am instrument -w -e class ai.desertant.llm.LLMDeviceTest -e llmModelPath /sdcard/Android/data/ai.desertant.llm.test/files/gemma4-e2b-silver.antk \
 *       ai.desertant.llm.test/ai.desertant.androidtest.HubTestRunner
 *
 * Add `-e llmRuns 3 -e llmOut <file>` to time greedy replies to `llmPrompt` (`llmMaxTokens` tokens each) and write
 * each run's figures and text, one line per run, to `<file>` in the app's files directory.
 */
@RunWith(AndroidJUnit4::class)
class LLMDeviceTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val args = InstrumentationRegistry.getArguments()

    @Test fun refusesAModelLargerThanThePhone() = runBlocking {
        val fit = LLM.checkCompatibility(context, LLMDescriptor.qwen4_35B_A3B)
        assertTrue("Qwen4 35B-A3B needs 32GB of memory, more than any phone has: $fit", fit is LLMCompatibility.Unsupported)
    }

    @Test fun describesACuratedModel() = runBlocking {
        assertEquals("Gemma 4 E2B Silver", LLMDescriptor.gemma4E2B.displayName)
        assertTrue(LLMDescriptor.gemma4E2B.approximateBytes > 1_000_000_000)
        assertFalse(LLM.isDownloaded(context, LLMDescriptor.qwen4_35B_A3B))
    }

    @Test fun splitsThinking() {
        val split = LLMThinkingParser.split("<think>two and two</think>Four.")
        assertEquals("two and two", split.thought?.trim())
        assertEquals("Four.", split.answer.trim())
    }

    @Test fun failsOnAFileThatIsNotAModel() = runBlocking {
        val bogus = File(context.cacheDir, "not-a-model.antk").apply { writeText("not a model") }
        try {
            LLM.load(context, bogus.absolutePath)
            fail("a text file must not load")
        } catch (expected: LLMLoadException) {}
    }

    @Test fun generatesFromAPushedModel() = runBlocking {
        val path = args.getString("llmModelPath")
        assumeTrue("pass llmModelPath to generate", path != null)
        LLM.load(context, path!!).use { llm ->
            assertEquals(LLMBackend.CPU, llm.info.backend)
            val reply = llm.respond("What is the capital of France? Answer in one word.", options = LLMOptions(maxTokens = 32, thinking = false))
            assertTrue("the reply names Paris: $reply", reply.contains("Paris"))
            assertRecordsWhereItRan("llm")

            // Cancelling the collector after two pieces ends the reply there.
            val pieces = llm.stream("Count from one to fifty in words.", options = LLMOptions(maxTokens = 200, thinking = false)).take(2).toList()
            assertEquals(2, pieces.size)

            llm.session(instructions = "Answer in one short sentence.").use { chat ->
                chat.respond("My name is Ada.", LLMOptions(maxTokens = 48, thinking = false))
                val name = chat.respond("What is my name?", LLMOptions(maxTokens = 48, thinking = false))
                assertTrue("the session remembers the name: $name", name.contains("Ada"))
                assertTrue(chat.position() > 0)
            }
        }
    }

    /** With `llmDownload`, a curated model's id: downloads it into the app's cache through the model store, then generates. */
    @Test fun downloadsACuratedModel() = runBlocking {
        val id = args.getString("llmDownload")
        assumeTrue("pass llmDownload to download a model", id != null)
        val descriptor = (LLMDescriptor.silver + LLMDescriptor.standard).first { it.id == id }
        var last: LLMDownloadProgress? = null
        LLM.load(context, descriptor) { last = it }.use { llm ->
            assertTrue(LLM.isDownloaded(context, descriptor))
            last?.let { assertEquals("a download reports its end", 1.0, it.fraction, 0.0) }
            val reply = llm.respond("What is the capital of France? Answer in one word.", options = LLMOptions(maxTokens = 32, thinking = false))
            assertTrue("the reply names Paris: $reply", reply.contains("Paris"))
        }
    }

    /** Timed greedy replies on one session per run, for the speed tables. */
    @Test fun timesGreedyReplies() = runBlocking {
        val path = args.getString("llmModelPath")
        val runs = args.getString("llmRuns")?.toInt() ?: 0
        assumeTrue("pass llmModelPath and llmRuns to time replies", path != null && runs > 0)
        // llmPromptBase64 carries a prompt that adb's shell quoting would mangle, such as one with non-ASCII text.
        val prompt = args.getString("llmPromptBase64")?.let { String(android.util.Base64.decode(it, android.util.Base64.DEFAULT)) }
            ?: args.getString("llmPrompt") ?: "Explain in a short paragraph why the sky is blue."
        val maxTokens = args.getString("llmMaxTokens")?.toInt() ?: 128
        val out = File(context.getExternalFilesDir(null), args.getString("llmOut") ?: "llm-bench.txt")
        val speculative = args.getString("llmSpeculative")?.toBoolean() ?: true
        out.writeText("")
        val loadStart = System.nanoTime()
        LLM.load(context, path!!).use { llm ->
            val loadSeconds = (System.nanoTime() - loadStart) / 1e9
            out.appendText("load\t$loadSeconds\tbackend=${llm.info.backend}\tcontext=${llm.info.defaultContext}\n")
            repeat(runs) { run ->
                llm.session().use { s ->
                    val text = s.respond(prompt, LLMOptions(maxTokens = maxTokens, thinking = false, speculative = speculative))
                    val st = s.lastGenerationStats()!!
                    val escaped = text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t")
                    out.appendText(
                        "run\t$run\tprompt=${st.promptTokens}\tgenerated=${st.generatedTokens}\tprefill_s=${st.prefillSeconds}" +
                            "\tdecode_s=${st.decodeSeconds}\tdecode_tps=${st.tokensPerSecond}\tprefill_tps=${st.prefillTokensPerSecond}" +
                            "\tspeculated=${st.usedSpeculation}\tdrafted=${st.draftedTokens}\taccepted=${st.acceptedDraftTokens}\ttext=$escaped\n",
                    )
                }
            }
        }
    }
}
