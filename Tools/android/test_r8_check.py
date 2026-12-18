"""The R8 check must fail on a renamed or removed JNI target, and pass on a kept one."""
import unittest

from r8_check import (HOST_CLASS, declared_host_methods, java_signature, parse_dex_methods, problems,
                      swift_lookups, unmangle)

LISTING = '\n'.join([
    'C d 16\t16\t3531\tai.desertant.DesertAntNative',
    'M d 1\t1\t47\tai.desertant.DesertAntNative <clinit>()',
    'M d 1\t1\t247\tai.desertant.DesertAntNative byte[] regexMatches(byte[],boolean,byte[],boolean)',
    'M d 1\t1\t43\tai.desertant.DesertAntNative int logLevel()',
    'M d 1\t1\t43\tai.desertant.DesertAntNative void log(int,byte[],byte[])',
    'M d 1\t1\t12\tai.desertant.emo.EmoNative long create(byte[],byte[],byte[])',
    'M d 1\t1\t12\tai.desertant.emo.EmoNative void a()',
])
SWIFT = '''
    gRegexMatches = env.pointee!.pointee.GetStaticMethodID(env, cls, "regexMatches", "([BZ[BZ)[B")
    gLog = optionalStaticMethod(env, cls, "log", "(I[B[B)V")
    gAudio = optionalStaticMethod(env, cls, "audioDecode", "([B)[B")
    let method = env.pointee!.pointee.GetStaticMethodID(env, cls, name, signature)
'''
KOTLIN = '''
    @JvmStatic
    fun regexMatches(
        patternUtf8: ByteArray,
    ): ByteArray = x

    @JvmStatic fun logLevel(): Int = 0
'''


class R8CheckTests(unittest.TestCase):
    def test_unmangle_follows_jni_naming(self):
        self.assertEqual(unmangle('Java_ai_desertant_redact_RedactNative_create'),
                         ('ai.desertant.redact.RedactNative', 'create'))
        self.assertEqual(unmangle('Java_ai_desertant_a_1b_C_run'), ('ai.desertant.a_b.C', 'run'))
        self.assertIsNone(unmangle('JNI_OnLoad'))

    def test_descriptors_print_like_apkanalyzer(self):
        self.assertEqual(java_signature('([BZ[BZ)[B'), ('byte[],boolean,byte[],boolean', 'byte[]'))
        self.assertEqual(java_signature('(I[B[B)V'), ('int,byte[],byte[]', 'void'))
        self.assertEqual(java_signature('()[B'), ('', 'byte[]'))
        self.assertEqual(java_signature('(Ljava/lang/String;)J'), ('java.lang.String', 'long'))

    def test_only_literal_lookups_are_read(self):
        self.assertEqual(set(swift_lookups(SWIFT)), {'regexMatches', 'log', 'audioDecode'})
        self.assertEqual(declared_host_methods(KOTLIN), {'regexMatches', 'logLevel'})

    def kept(self):
        return (
            {'arm64-v8a': {('ai.desertant.emo.EmoNative', 'create')}},
            parse_dex_methods(LISTING),
            {'regexMatches', 'logLevel'},
            swift_lookups(SWIFT),
        )

    def test_a_kept_build_passes_and_optional_lookups_the_host_lacks_are_ignored(self):
        self.assertEqual(problems(*self.kept()), [])

    def test_a_declared_native_method_missing_from_one_abi_fails(self):
        exports, dex, declared, lookups = self.kept()
        expected = exports['arm64-v8a'].copy()
        exports['x86_64'] = set()
        self.assertEqual(
            ['x86_64: ai.desertant.emo.EmoNative.create is missing from libDesertAnt.so'],
            problems(exports, dex, declared, lookups, expected=expected),
        )

    def test_a_renamed_native_method_fails(self):
        exports, dex, declared, lookups = self.kept()
        dex['ai.desertant.emo.EmoNative'] = {'a': {('', 'void')}}
        self.assertIn('has no method', problems(exports, dex, declared, lookups)[0])

    def test_a_renamed_native_class_fails(self):
        exports, dex, declared, lookups = self.kept()
        del dex['ai.desertant.emo.EmoNative']
        self.assertIn('not in the dex', problems(exports, dex, declared, lookups)[0])

    def test_a_removed_host_callback_fails(self):
        exports, dex, declared, lookups = self.kept()
        del dex[HOST_CLASS]['logLevel']
        self.assertIn('logLevel', problems(exports, dex, declared, lookups)[0])

    def test_a_changed_host_signature_fails(self):
        exports, dex, declared, lookups = self.kept()
        dex[HOST_CLASS]['regexMatches'] = {('byte[]', 'byte[]')}
        self.assertIn('regexMatches', problems(exports, dex, declared, lookups)[0])

    def test_no_exports_is_a_failure_not_a_pass(self):
        _, dex, declared, lookups = self.kept()
        self.assertIn('nothing to check', problems({}, dex, declared, lookups)[0])

    def test_a_lookup_is_required_even_when_kotlin_no_longer_declares_it(self):
        # Swift still calls GetStaticMethodID for it, so deleting the Kotlin side
        # (or its @JvmStatic) must not silently drop the requirement.
        exports, dex, declared, lookups = self.kept()
        del dex[HOST_CLASS]['regexMatches']
        found = problems(exports, dex, declared - {'regexMatches'}, lookups)
        self.assertEqual(len(found), 1)
        self.assertIn('regexMatches', found[0])
        self.assertIn('JNI.swift looks it up', found[0])

    def test_an_optional_callback_losing_its_jvmstatic_fails(self):
        # R8 then removes the unused instance method, and the lookup would fail
        # without a sound: JNI.swift clears the error and downloads stop.
        exports, dex, declared, lookups = self.kept()
        del dex[HOST_CLASS]['log']
        found = problems(exports, dex, declared - {'log'}, lookups)
        self.assertEqual(len(found), 1)
        self.assertIn('log is not in the dex', found[0])

    def test_a_callback_the_host_never_implements_is_not_an_error(self):
        exports, dex, declared, lookups = self.kept()
        self.assertIn('audioDecode', lookups)
        self.assertNotIn('audioDecode', dex[HOST_CLASS])
        self.assertEqual(problems(exports, dex, declared, lookups), [])

if __name__ == '__main__':
    unittest.main()
