package ai.desertant.androidtest

import ai.desertant.core.DesertAnt
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue

/**
 * Fails unless [modelId]'s latest call succeeded and recorded where each of its
 * graphs ran. Call it right after a call that runs the model.
 */
internal fun assertRecordsWhereItRan(modelId: String) {
    val run = DesertAnt.recentRuns(modelId).lastOrNull()
    assertNotNull("no $modelId call was recorded", run)
    assertTrue("the latest $modelId call failed", run!!.succeeded)
    assertTrue("$modelId ran but recorded no graph", run.graphs.isNotEmpty())
    for (graph in run.graphs) {
        assertTrue("$modelId's ${graph.graph} recorded no processors", graph.processors.isNotEmpty())
    }
}
