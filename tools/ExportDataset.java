import ru.coursework.digits.infrastructure.image.StandardImagePreprocessor;
import ru.coursework.digits.infrastructure.mnist.IdxDigitDataset;
import java.awt.image.BufferedImage;
import java.io.*;
import java.nio.file.*;

public final class ExportDataset {
    public static void main(String[] args) throws Exception {
        var data = IdxDigitDataset.load(Path.of(args[0]), Path.of(args[1]));
        var preprocessor = new StandardImagePreprocessor();

        try (var out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(args[2]))))) {
            for (int i = 0; i < data.size(); i++) {
                double[] raw = data.get(i).pixels();
                var image = new BufferedImage(28, 28, BufferedImage.TYPE_INT_RGB);

                for (int p = 0; p < raw.length; p++) {
                    int gray = 255 - (int) Math.round(raw[p] * 255);
                    image.setRGB(p % 28, p / 28, gray * 0x010101);
                }

                for (double pixel : preprocessor.preprocess(image)) {
                    out.writeFloat((float) pixel);
                }
            }
        }
        System.out.println("Exported " + data.size() + " normalized samples to " + args[2]);
    }
}
