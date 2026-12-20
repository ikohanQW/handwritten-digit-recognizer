package ru.coursework.digits.infrastructure.image;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;

public final class ImageFileReader {
    private ImageFileReader() {}

    public static BufferedImage read(Path path) throws IOException {
        BufferedImage image = ImageIO.read(path.toFile());
        if (image == null) {
            throw new IOException("формат не поддерживается");
        }
        return image;
    }
}
