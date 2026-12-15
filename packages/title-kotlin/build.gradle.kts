plugins { id("ai.desertant.model-sdk") }

desertAntSdk {
    description = "On-device titles and descriptions for passages of text."
}

dependencies {
    implementation(libs.kotlinx.coroutines.core)
    testImplementation(libs.junit)
    androidTestImplementation(project(":emo"))
}
