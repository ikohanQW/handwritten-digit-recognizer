package ru.coursework.digits.infrastructure.image;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.port.ImagePreprocessorPort;

import java.awt.Color;
import java.awt.image.BufferedImage;

public final class StandardImagePreprocessor implements ImagePreprocessorPort {
    private static final double INK_THRESHOLD = 0.12;
    private static final int TARGET_BOX = 20;

    @Override
    public double[] preprocess(BufferedImage image) {
        if (image == null || image.getWidth() < 1 || image.getHeight() < 1) {
            throw new IllegalArgumentException("Изображение отсутствует");
        }
        double[][] ink = toInk(image);

        if (borderAverage(ink) > 0.5) {
            invert(ink);
        }

        Bounds bounds = findBounds(ink);

        if (bounds == null) {
            return new double[DigitSample.PIXEL_COUNT];
        }

        return normalizeInk(ink, bounds);
    }

    public double[] normalize(double[] pixels) {
        new DigitSample(pixels, 0);
        double[][] ink = new double[DigitSample.HEIGHT][DigitSample.WIDTH];

        for (int y = 0; y < DigitSample.HEIGHT; y++) {
            System.arraycopy(pixels, y * DigitSample.WIDTH, ink[y], 0, DigitSample.WIDTH);
        }

        Bounds bounds = findBounds(ink);

        return bounds == null ? new double[DigitSample.PIXEL_COUNT] : normalizeInk(ink, bounds);
    }

    private double[] normalizeInk(double[][] ink, Bounds bounds) {
        int sourceWidth = bounds.right - bounds.left + 1;
        int sourceHeight = bounds.bottom - bounds.top + 1;
        double scale = Math.min(TARGET_BOX / (double) sourceWidth, TARGET_BOX / (double) sourceHeight);
        int scaledWidth = Math.max(1, (int) Math.round(sourceWidth * scale));
        int scaledHeight = Math.max(1, (int) Math.round(sourceHeight * scale));

        double[] result = new double[DigitSample.PIXEL_COUNT];
        int offsetX = (DigitSample.WIDTH - scaledWidth) / 2;
        int offsetY = (DigitSample.HEIGHT - scaledHeight) / 2;

        for (int y = 0; y < scaledHeight; y++) {
            for (int x = 0; x < scaledWidth; x++) {
                result[(offsetY + y) * DigitSample.WIDTH + offsetX + x] = areaAverage(
                        ink, bounds, x, y, scaledWidth, scaledHeight);
            }
        }

        return centerByMass(result);
    }

    private double areaAverage(double[][] ink, Bounds bounds, int x, int y, int width, int height) {
        double left = bounds.left + x * (bounds.right - bounds.left + 1.0) / width;
        double right = bounds.left + (x + 1) * (bounds.right - bounds.left + 1.0) / width;
        double top = bounds.top + y * (bounds.bottom - bounds.top + 1.0) / height;
        double bottom = bounds.top + (y + 1) * (bounds.bottom - bounds.top + 1.0) / height;
        double total = 0.0;

        for (int sy = (int) top; sy < Math.ceil(bottom); sy++) {
            for (int sx = (int) left; sx < Math.ceil(right); sx++) {
                double overlapX = Math.min(right, sx + 1.0) - Math.max(left, sx);
                double overlapY = Math.min(bottom, sy + 1.0) - Math.max(top, sy);
                total += ink[sy][sx] * overlapX * overlapY;
            }
        }

        return clamp(total / ((right - left) * (bottom - top)));
    }

    private double[] centerByMass(double[] pixels) {
        double mass = 0.0;
        double momentX = 0.0;
        double momentY = 0.0;

        for (int y = 0; y < DigitSample.HEIGHT; y++) {
            for (int x = 0; x < DigitSample.WIDTH; x++) {
                double value = pixels[y * DigitSample.WIDTH + x];
                mass += value;
                momentX += x * value;
                momentY += y * value;
            }
        }

        if (mass == 0.0) {
            return pixels;
        }

        int dx = (int) Math.round(13.5 - momentX / mass);
        int dy = (int) Math.round(13.5 - momentY / mass);
        double[] centered = new double[pixels.length];

        for (int y = 0; y < DigitSample.HEIGHT; y++) {
            for (int x = 0; x < DigitSample.WIDTH; x++) {
                int targetX = x + dx;
                int targetY = y + dy;

                if (targetX >= 0 && targetX < DigitSample.WIDTH && targetY >= 0 && targetY < DigitSample.HEIGHT) {
                    centered[targetY * DigitSample.WIDTH + targetX] = pixels[y * DigitSample.WIDTH + x];
                }
            }
        }

        return centered;
    }

    @Override
    public BufferedImage createPreview(double[] pixels, int scale) {
        if (pixels == null || pixels.length != DigitSample.PIXEL_COUNT || scale < 1 || scale > 64) {
            throw new IllegalArgumentException("Некорректный предпросмотр");
        }

        BufferedImage preview = new BufferedImage(
                DigitSample.WIDTH * scale,
                DigitSample.HEIGHT * scale,
                BufferedImage.TYPE_BYTE_GRAY
        );

        for (int y = 0; y < preview.getHeight(); y++) {
            for (int x = 0; x < preview.getWidth(); x++) {
                double pixel = pixels[(y / scale) * DigitSample.WIDTH + x / scale];
                int value = (int) Math.round(clamp(pixel) * 255);
                preview.setRGB(x, y, new Color(value, value, value).getRGB());
            }
        }

        return preview;
    }

    private double[][] toInk(BufferedImage image) {
        double[][] result = new double[image.getHeight()][image.getWidth()];

        for (int y = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                int rgb = image.getRGB(x, y);
                double alpha = ((rgb >>> 24) & 0xFF) / 255.0;
                double red = (rgb >> 16) & 0xFF;
                double green = (rgb >> 8) & 0xFF;
                double blue = rgb & 0xFF;
                double luminance = (0.2126 * red + 0.7152 * green + 0.0722 * blue) / 255.0;
                result[y][x] = alpha * (1.0 - luminance);
            }
        }

        return result;
    }

    private double borderAverage(double[][] values) {
        int height = values.length;
        int width = values[0].length;
        double total = 0.0;
        int count = 0;

        for (int x = 0; x < width; x++) {
            total += values[0][x] + values[height - 1][x];
            count += 2;
        }

        for (int y = 1; y < height - 1; y++) {
            total += values[y][0] + values[y][width - 1];
            count += 2;
        }

        return total / Math.max(1, count);
    }

    private void invert(double[][] values) {
        for (int y = 0; y < values.length; y++) {
            for (int x = 0; x < values[y].length; x++) {
                values[y][x] = 1.0 - values[y][x];
            }
        }
    }

    private Bounds findBounds(double[][] values) {
        int left = values[0].length;
        int right = -1;
        int top = values.length;
        int bottom = -1;

        for (int y = 0; y < values.length; y++) {
            for (int x = 0; x < values[y].length; x++) {
                if (values[y][x] > INK_THRESHOLD) {
                    left = Math.min(left, x);
                    right = Math.max(right, x);
                    top = Math.min(top, y);
                    bottom = Math.max(bottom, y);
                }
            }
        }

        return right < left ? null : new Bounds(left, right, top, bottom);
    }

    private double clamp(double value) {
        return Math.max(0.0, Math.min(1.0, value));
    }

    private record Bounds(int left, int right, int top, int bottom) {
    }
}
