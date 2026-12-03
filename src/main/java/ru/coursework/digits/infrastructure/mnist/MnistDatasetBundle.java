package ru.coursework.digits.infrastructure.mnist;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import ru.coursework.digits.domain.port.DigitDatasetPort;

public record MnistDatasetBundle(DigitDatasetPort training, DigitDatasetPort validation) {
    public static final String TRAIN_IMAGES = "train-images-idx3-ubyte.gz";
    public static final String TRAIN_LABELS = "train-labels-idx1-ubyte.gz";
    public static final String TEST_IMAGES = "t10k-images-idx3-ubyte.gz";
    public static final String TEST_LABELS = "t10k-labels-idx1-ubyte.gz";

    public static MnistDatasetBundle load(Path directory) throws IOException {
        requireFiles(directory);

        return new MnistDatasetBundle(
                new NormalizedDigitDataset(IdxDigitDataset.load(directory.resolve(TRAIN_IMAGES), directory.resolve(TRAIN_LABELS))),
                new NormalizedDigitDataset(loadValidation(directory))
        );
    }

    public static IdxDigitDataset loadValidation(Path directory) throws IOException {
        return IdxDigitDataset.load(directory.resolve(TEST_IMAGES), directory.resolve(TEST_LABELS));
    }

    public static boolean isPresent(Path directory) {
        return Files.isRegularFile(directory.resolve(TRAIN_IMAGES))
                && Files.isRegularFile(directory.resolve(TRAIN_LABELS))
                && Files.isRegularFile(directory.resolve(TEST_IMAGES))
                && Files.isRegularFile(directory.resolve(TEST_LABELS));
    }

    private static void requireFiles(Path directory) throws IOException {
        if (!isPresent(directory)) {
            throw new IOException("В выбранной папке отсутствуют четыре файла MNIST в формате IDX/GZIP");
        }
    }
}
