package ru.coursework.digits.domain.model;

import java.util.Arrays;

public record DigitSample(double[] pixels, int label) {
    public static final int WIDTH = 28;
    public static final int HEIGHT = 28;
    public static final int PIXEL_COUNT = WIDTH * HEIGHT;

    public DigitSample {
        if (pixels == null || pixels.length != PIXEL_COUNT) {
            throw new IllegalArgumentException("Изображение должно содержать 784 пикселя");
        }

        if (label < 0 || label > 9) {
            throw new IllegalArgumentException("Метка цифры должна находиться в диапазоне от 0 до 9");
        }
        pixels = Arrays.copyOf(pixels, pixels.length);

        for (double pixel : pixels) {
            if (!Double.isFinite(pixel) || pixel < 0.0 || pixel > 1.0) {
                throw new IllegalArgumentException("Яркость пикселя должна находиться в диапазоне [0; 1]");
            }
        }
    }

    @Override
    public double[] pixels() {
        return Arrays.copyOf(pixels, pixels.length);
    }
}
