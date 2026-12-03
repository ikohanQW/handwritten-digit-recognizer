package ru.coursework.digits.infrastructure.mnist;

import ru.coursework.digits.domain.model.DigitSample;

import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.zip.GZIPInputStream;

public final class MnistExampleSource {
    private final Random random = new Random();
    private List<DigitSample> bundled;
    private IdxDigitDataset external;
    private String externalKey;
    private int previousIndex = -1;

    public synchronized Example next(Path directory) throws IOException {
        Path images = directory.resolve(MnistDatasetBundle.TEST_IMAGES);
        Path labels = directory.resolve(MnistDatasetBundle.TEST_LABELS);

        if (Files.isRegularFile(images) && Files.isRegularFile(labels)) {
            try {
                String key = directory.toAbsolutePath().normalize() + ":"
                        + Files.getLastModifiedTime(images) + ":" + Files.getLastModifiedTime(labels);

                if (!key.equals(externalKey)) {
                    external = MnistDatasetBundle.loadValidation(directory);
                    externalKey = key;
                }

                return new Example(external.get(index(external.size())), "MNIST из выбранной папки");
            } catch (IOException exception) {
                return new Example(bundled().get(index(bundled().size())),
                        "Встроенный MNIST: файлы в выбранной папке прочитать не удалось");
            }
        }

        return new Example(bundled().get(index(bundled().size())), "Встроенный MNIST");
    }

    private int index(int size) {
        int index = random.nextInt(size);

        if (index == previousIndex && size > 1) {
            index = (index + 1) % size;
        }

        previousIndex = index;

        return index;
    }

    private List<DigitSample> bundled() throws IOException {
        if (bundled != null) {
            return bundled;
        }

        var stream = getClass().getResourceAsStream("/model/mnist-examples.bin.gz");

        if (stream == null) {
            throw new IOException("Не найдены встроенные примеры MNIST");
        }

        try (stream; var input = new DataInputStream(new GZIPInputStream(stream))) {
            int count = input.readInt();

            if (count < 1 || count > 10000) {
                throw new IOException("Повреждены встроенные примеры MNIST");
            }

            List<DigitSample> result = new ArrayList<>(count);

            for (int i = 0; i < count; i++) {
                int label = input.readUnsignedByte();
                double[] pixels = new double[784];

                for (int p = 0; p < pixels.length; p++) {
                    pixels[p] = input.readUnsignedByte() / 255.0;
                }

                result.add(new DigitSample(pixels, label));
            }

            bundled = List.copyOf(result);

            return bundled;
        }
    }

    public record Example(DigitSample sample, String source) {
    }
}
