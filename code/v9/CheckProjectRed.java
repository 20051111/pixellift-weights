// java -Djava.awt.headless=true code/v9/CheckProjectRed.java <beta.zip> <PixelLift-GTNH-input.zip>
import java.io.InputStream;
import java.util.Arrays;
import java.util.zip.ZipFile;
import javax.imageio.ImageIO;

class CheckProjectRed {
    public static void main(String[] args) throws Exception {
        ImageIO.setUseCache(false);
        int integration = 0, fabrication = 0, timer = 0;
        try (var pack = new ZipFile(args[0]); var reference = new ZipFile(args[1])) {
            if (pack.size() != 75402) throw new AssertionError("Wrong ZIP size");
            var entries = reference.entries();
            while (entries.hasMoreElements()) {
                var entry = entries.nextElement();
                String n = entry.getName();
                if (!n.matches("assets/projectred/textures/blocks/(integration|fabrication)/surface/.+-[0-9]+[.]png"))
                    continue;
                try (InputStream image = pack.getInputStream(pack.getEntry(n));
                     InputStream original = reference.getInputStream(entry)) {
                    byte[] data = image.readAllBytes();
                    if (!Arrays.equals(data, original.readAllBytes())) throw new AssertionError(n);
                    var bitmap = ImageIO.read(new java.io.ByteArrayInputStream(data));
                    if (bitmap == null || bitmap.getWidth() != 32 || bitmap.getHeight() != 32)
                        throw new AssertionError(n);
                }
                if (n.contains("/integration/")) integration++;
                else fabrication++;
                if (n.contains("/TIME-")) timer++;
            }
        }
        System.out.printf("integration=%d fabrication=%d TIME=%d%n", integration, fabrication, timer);
        if (integration != 120 || fabrication != 90 || timer != 6) throw new AssertionError();
    }
}
