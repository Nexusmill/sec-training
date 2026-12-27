import java.io.File;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.Key;
import java.security.KeyStore;
import java.security.MessageDigest;
import java.security.PrivateKey;
import java.security.Provider;
import java.security.PublicKey;
import java.security.Security;
import java.security.Signature;
import java.util.Arrays;
import java.util.Collections;

/** Signs raw message files with the pinned YubiKey PIV key via SunPKCS11.
 * Key selected by SPKI SHA-256. PIN read from stdin into byte[] then ASCII char[]; BOTH wiped in one finally before signing.
 * Enforces 1..16 input files and strictly bounded (<16 MiB) streaming reads before allocation.
 */
public class YkRawSign {
    private static final int MAX_INPUT_BYTES = 16 * 1024 * 1024;

    static String hex(byte[] b) {
        StringBuilder sb = new StringBuilder(b.length * 2);
        for (byte x : b) {
            sb.append(Character.forDigit((x >> 4) & 0xF, 16));
            sb.append(Character.forDigit(x & 0xF, 16));
        }
        return sb.toString();
    }

    static byte[] readBounded(Path p) throws Exception {
        byte[] buf = new byte[MAX_INPUT_BYTES];
        int n = 0;
        try (InputStream in = Files.newInputStream(p)) {
            int r;
            while (n < buf.length && (r = in.read(buf, n, buf.length - n)) != -1) {
                n += r;
            }
        }
        if (n == 0 || n >= MAX_INPUT_BYTES) {
            throw new IllegalArgumentException("input file empty or >= 16 MiB");
        }
        return Arrays.copyOf(buf, n);
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 4 || (args.length - 3) < 1 || (args.length - 3) > 16) {
            System.err.println("ERR usage: YkRawSign <cfg> <expectedSpkiSha256> <outDir> <in1> [in2 ...] (1..16 files)");
            System.exit(3);
        }
        String cfgPath = args[0];
        String wantSha = args[1].toLowerCase();
        String outDir = args[2];
        try {
            Provider p = Security.getProvider("SunPKCS11").configure(new File(cfgPath).getPath());
            Security.addProvider(p);
            KeyStore ks = KeyStore.getInstance("PKCS11", p);

            byte[] pinRaw = new byte[128];
            char[] pinChars = null;
            try {
                int pinLen = 0;
                int b;
                while ((b = System.in.read()) != -1) {
                    if (b == '\n' || b == '\r') break;
                    if (pinLen >= pinRaw.length - 1) {
                        throw new IllegalArgumentException("PIN input exceeds maximum length");
                    }
                    pinRaw[pinLen++] = (byte) b;
                }
                if (pinLen == 0) {
                    throw new IllegalArgumentException("empty PIN on stdin");
                }
                pinChars = new char[pinLen];
                for (int k = 0; k < pinLen; k++) {
                    int v = pinRaw[k] & 0xFF;
                    if (v < 0x21 || v > 0x7E) {
                        throw new IllegalArgumentException("non-printable-ASCII PIN byte");
                    }
                    pinChars[k] = (char) v;
                }
                ks.load(null, pinChars);
            } finally {
                if (pinChars != null) {
                    Arrays.fill(pinChars, '\0');
                }
                Arrays.fill(pinRaw, (byte) 0);
            }

            PrivateKey privKey = null;
            PublicKey pubKey = null;
            for (String alias : Collections.list(ks.aliases())) {
                Key k = ks.getKey(alias, null);
                java.security.cert.Certificate c = ks.getCertificate(alias);
                if (!(k instanceof PrivateKey) || c == null) {
                    continue;
                }
                byte[] spki = c.getPublicKey().getEncoded();
                String sha = hex(MessageDigest.getInstance("SHA-256").digest(spki));
                if (sha.equals(wantSha)) {
                    privKey = (PrivateKey) k;
                    pubKey = c.getPublicKey();
                    break;
                }
            }
            if (privKey == null || pubKey == null) {
                System.err.println("ERR no PKCS11 private key matching expected SPKI sha256 (wrong key/alias)");
                System.exit(4);
            }
            for (int i = 0; i < args.length - 3; i++) {
                byte[] msg = readBounded(Paths.get(args[i + 3]));
                Signature s = Signature.getInstance("SHA384withECDSA", p);
                s.initSign(privKey);
                s.update(msg);
                byte[] der = s.sign();
                Signature v = Signature.getInstance("SHA384withECDSA", p);
                v.initVerify(pubKey);
                v.update(msg);
                if (!v.verify(der)) {
                    throw new SecurityException("JCA self-verify failed for index " + i);
                }
                Files.write(Paths.get(outDir, "sig_" + i + ".bin"), der);
                System.out.println("OK signed input " + i + " (" + der.length + " DER bytes)");
            }
        } catch (Exception e) {
            String m = String.valueOf(e.getMessage());
            System.err.println("ERR " + e.getClass().getSimpleName() + ": " + m);
            if (m.contains("CKR_PIN_INCORRECT") || m.contains("PIN")) {
                System.exit(2);
            }
            System.exit(5);
        }
    }
}
