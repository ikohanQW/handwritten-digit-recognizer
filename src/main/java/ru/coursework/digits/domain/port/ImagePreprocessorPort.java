package ru.coursework.digits.domain.port;

import java.awt.image.BufferedImage;

public interface ImagePreprocessorPort {
    double[] preprocess(BufferedImage image);

    BufferedImage createPreview(double[] pixels, int scale);
}
