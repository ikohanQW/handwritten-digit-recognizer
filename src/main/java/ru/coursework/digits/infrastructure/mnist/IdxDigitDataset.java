package ru.coursework.digits.infrastructure.mnist;

import ru.coursework.digits.domain.model.DigitSample;
import ru.coursework.digits.domain.port.DigitDatasetPort;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.zip.GZIPInputStream;

public final class IdxDigitDataset implements DigitDatasetPort {
    private static final int IMAGE_MAGIC = 2051;
    private static final int LABEL_MAGIC = 2049;
    private static final int MAX_IMAGE_COUNT = 100_000;

    private final byte[][] images;
    private final byte[] labels;

    private IdxDigitDataset(byte[][] images, byte[] labels) {
        this.images = images;
        this.labels = labels;
    }

    public static IdxDigitDataset load(Path imageFile, Path labelFile) throws IOException {
        byte[][] images;

        try (DataInputStream input = new DataInputStream(new BufferedInputStream(open(imageFile)))) {
            if (input.readInt() != IMAGE_MAGIC) {
                throw new IOException("Некорректный формат файла изображений MNIST");
            }

            int count = input.readInt();
            int rows = input.readInt();
            int columns = input.readInt();

            if (rows != DigitSample.HEIGHT || columns != DigitSample.WIDTH) {
                throw new IOException("Ожидались изображения MNIST размером 28×28");
            }

            if (count < 1 || count > MAX_IMAGE_COUNT) {
                throw new IOException("Число изображений MNIST должно быть от 1 до " + MAX_IMAGE_COUNT);
            }
            images = new byte[count][DigitSample.PIXEL_COUNT];

            for (byte[] image : images) {
                if (Thread.currentThread().isInterrupted()) {
                    throw new InterruptedIOException("Чтение MNIST отменено");
                }

                input.readFully(image);
            }
        }

        byte[] labels;

        try (DataInputStream input = new DataInputStream(new BufferedInputStream(open(labelFile)))) {
            if (input.readInt() != LABEL_MAGIC) {
                throw new IOException("Некорректный формат файла меток MNIST");
            }

            int count = input.readInt();

            if (count != images.length) {
                throw new IOException("Число изображений и меток MNIST не совпадает");
            }
            labels = new byte[count];
            input.readFully(labels);

            for (byte label : labels) {
                if (Byte.toUnsignedInt(label) > 9) {
                    throw new IOException("Метки MNIST должны находиться в диапазоне от 0 до 9");
                }
            }
        }

        return new IdxDigitDataset(images, labels);
    }

    @Override
    public int size() {
        return images.length;
    }

    @Override
    public DigitSample get(int index) {
        byte[] source = images[index];
        double[] pixels = new double[source.length];

        for (int pixel = 0; pixel < source.length; pixel++) {
            pixels[pixel] = Byte.toUnsignedInt(source[pixel]) / 255.0;
        }

        return new DigitSample(pixels, Byte.toUnsignedInt(labels[index]));
    }

    private static InputStream open(Path path) throws IOException {
        InputStream stream = Files.newInputStream(path);

        try {
            return path.getFileName().toString().endsWith(".gz") ? new GZIPInputStream(stream) : stream;
        } catch (IOException exception) {
            stream.close();
            throw exception;
        }
    }
}
