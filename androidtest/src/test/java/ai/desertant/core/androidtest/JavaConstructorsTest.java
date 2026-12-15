package ai.desertant.core.androidtest;

import static org.junit.Assert.assertNotNull;

import ai.desertant.align.Align;
import ai.desertant.clear.Clear;
import ai.desertant.core.ComputeUnits;
import ai.desertant.ear.Ear;
import ai.desertant.emo.Emo;
import ai.desertant.eye.Eye;
import ai.desertant.face.Face;
import ai.desertant.face.FaceDetector;
import ai.desertant.gist.Gist;
import ai.desertant.moderator.Moderator;
import ai.desertant.redact.Redact;
import ai.desertant.shapes.Shapes;
import ai.desertant.title.Titles;
import ai.desertant.toxic.Toxic;
import ai.desertant.uhm.Uhm;
import ai.desertant.voz.Voz;
import ai.desertant.who.Who;
import android.content.Context;
import java.util.Arrays;
import java.util.List;
import org.junit.Test;

/**
 * Java apps build every model as they did before computeUnits: with a context and a directory, with a context alone,
 * and with the compute units too. A model whose Kotlin constructor gains a defaulted parameter without
 * {@code @JvmOverloads} drops the shorter JVM constructors, and Java callers stop compiling.
 */
public class JavaConstructorsTest {
    /** Never called: this file compiling is half the check. */
    static List<AutoCloseable> javaCallers(Context c, String directory) {
        return Arrays.asList(
            new Align(c, directory), new Clear(c, directory), new Ear(c, directory), new Emo(c, directory),
            new Eye(c, directory), new Eye(c, directory, true), new Face(c, directory), new FaceDetector(c, directory),
            new Gist(c, directory), new Moderator(c, directory), new Redact(c, directory), new Shapes(c, directory),
            new Titles(c, directory), new Toxic(c, directory), new Uhm(c, directory), new Voz(c, directory),
            new Who(c, directory),
            new Emo(c), new Voz(c, directory, ComputeUnits.CPU_ONLY), new Eye(c, directory, false, ComputeUnits.ALL));
    }

    static final List<Class<?>> MODELS = Arrays.asList(Align.class, Clear.class, Ear.class, Emo.class, Eye.class,
        Face.class, FaceDetector.class, Gist.class, Moderator.class, Redact.class, Shapes.class, Titles.class,
        Toxic.class, Uhm.class, Voz.class, Who.class);

    /** The other half, on the compiled classes: the JVM constructors every model keeps. */
    @Test
    public void everyModelKeepsItsJavaConstructors() throws NoSuchMethodException {
        for (Class<?> model : MODELS) {
            assertNotNull(model.getConstructor(Context.class));
            assertNotNull(model.getConstructor(Context.class, String.class));
        }
        for (Class<?> model : MODELS) {
            if (model != Eye.class) assertNotNull(model.getConstructor(Context.class, String.class, ComputeUnits.class));
        }
        assertNotNull(Eye.class.getConstructor(Context.class, String.class, boolean.class));
        assertNotNull(Eye.class.getConstructor(Context.class, String.class, boolean.class, ComputeUnits.class));
    }
}
