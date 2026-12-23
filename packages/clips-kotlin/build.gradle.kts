plugins { id("ai.desertant.model-sdk") }

desertAntSdk {
    description = "On-device selection of highlights from transcripts."
}

dependencies {
    implementation(libs.kotlinx.coroutines.core)
    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
}
