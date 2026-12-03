package ru.coursework.digits.infrastructure.mnist;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Consumer;

public final class MnistDownloader {
    private static final String BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/";

    public void download(Path directory, Consumer<DownloadProgress> progressListener)
            throws IOException, InterruptedException {
        Files.createDirectories(directory);
        Map<String, String> files = new LinkedHashMap<>();
        files.put(MnistDatasetBundle.TRAIN_IMAGES, BASE_URL + MnistDatasetBundle.TRAIN_IMAGES);
        files.put(MnistDatasetBundle.TRAIN_LABELS, BASE_URL + MnistDatasetBundle.TRAIN_LABELS);
        files.put(MnistDatasetBundle.TEST_IMAGES, BASE_URL + MnistDatasetBundle.TEST_IMAGES);
        files.put(MnistDatasetBundle.TEST_LABELS, BASE_URL + MnistDatasetBundle.TEST_LABELS);

        int completed = 0;
        HttpClient client = null;

        for (Map.Entry<String, String> entry : files.entrySet()) {
            if (Thread.currentThread().isInterrupted()) {
                throw new InterruptedException("Загрузка MNIST отменена");
            }

            Path target = directory.resolve(entry.getKey());

            if (!Files.isRegularFile(target)) {
                if (client == null) {
                    client = HttpClient.newBuilder()
                            .connectTimeout(Duration.ofSeconds(20))
                            .followRedirects(HttpClient.Redirect.NORMAL)
                            .build();
                }

                HttpRequest request = HttpRequest.newBuilder(URI.create(entry.getValue()))
                        .timeout(Duration.ofMinutes(3))
                        .GET()
                        .build();
                Path temporary = Files.createTempFile(directory, entry.getKey() + "-", ".part");

                try {
                    HttpResponse<Path> response = client.send(request, HttpResponse.BodyHandlers.ofFile(temporary));

                    if (response.statusCode() != 200) {
                        throw new IOException("Сервер MNIST вернул код " + response.statusCode());
                    }

                    if (Thread.currentThread().isInterrupted()) {
                        throw new InterruptedException("Загрузка MNIST отменена");
                    }

                    Files.move(temporary, target, StandardCopyOption.REPLACE_EXISTING);
                } finally {
                    Files.deleteIfExists(temporary);
                }
            }
            completed++;
            progressListener.accept(new DownloadProgress(entry.getKey(), completed, files.size()));
        }
    }

    public record DownloadProgress(String fileName, int completedFiles, int totalFiles) {
        public double fraction() {
            return completedFiles / (double) totalFiles;
        }
    }
}
