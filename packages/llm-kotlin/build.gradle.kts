plugins { id("ai.desertant.model-sdk") }

desertAntSdk {
    displayName = "Desert Ant LLM"
    description = "On-device open-weight LLMs for Android: streaming chat with Gemma 4, Qwen3.5 and Ministral 3."
}

android {
    defaultConfig { consumerProguardFiles("consumer-rules.pro") }
}

dependencies {
    // `stream` returns a Flow, so apps get kotlinx-coroutines through this SDK.
    api(libs.kotlinx.coroutines.core)
    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
}
