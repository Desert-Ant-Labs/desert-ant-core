package ai.desertant.consumer

import ai.desertant.llm.LLM
import ai.desertant.llm.LLMDescriptor
import android.content.Context

suspend fun llm(context: Context): String = LLM.load(context, LLMDescriptor.gemma4E2B).use { llm ->
    llm.session(instructions = "Answer in one short sentence.").use { chat ->
        chat.respond("What is the capital of France?")
    }
}
