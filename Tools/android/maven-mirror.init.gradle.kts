// CI only (ci-setup.sh maven-mirror). Maven Central answers 429 to shared runner
// addresses, so Google's copy of it is asked first. The declared repositories stay
// as the fallback for anything the copy lacks.
beforeSettings {
    listOf(pluginManagement.repositories, dependencyResolutionManagement.repositories).forEach {
        it.maven {
            name = "MavenCentralMirror"
            setUrl("https://maven-central.storage-download.googleapis.com/maven2/")
            content {
                excludeGroupByRegex("androidx\\..*")
                excludeGroupByRegex("com\\.android(\\..*)?")
            }
        }
    }
}
