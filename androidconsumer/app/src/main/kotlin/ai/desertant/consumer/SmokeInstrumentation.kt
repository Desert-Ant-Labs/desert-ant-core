package ai.desertant.consumer

import android.app.Activity
import android.app.Instrumentation
import android.os.Bundle
import android.util.Log

/**
 * Runs [smoke] inside the minified release app and reports through
 * `am instrument`: result code -1 and `SMOKE OK ...` on success, anything else
 * with the stack trace on failure. Catches Throwable on purpose: a missing JNI
 * symbol is an UnsatisfiedLinkError, an Error.
 */
class SmokeInstrumentation : Instrumentation() {
    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        start()
    }

    override fun onStart() {
        val results = Bundle()
        try {
            val report = smoke(targetContext)
            check(report.tongueLanguage == "es") { "Tongue detected ${report.tongueLanguage}, expected es" }
            results.putString("stream", "\nSMOKE OK: created ${report.created.joinToString()}\n")
            finish(Activity.RESULT_OK, results)
        } catch (failure: Throwable) {
            results.putString("stream", "\nSMOKE FAILED: ${Log.getStackTraceString(failure)}\n")
            finish(Activity.RESULT_CANCELED, results)
        }
    }
}
