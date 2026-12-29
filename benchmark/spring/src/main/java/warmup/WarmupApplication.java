package warmup;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/** Only built while the image is made, so that Maven downloads its libraries. */
@SpringBootApplication
public class WarmupApplication {

    public static void main(String[] args) {
        SpringApplication.run(WarmupApplication.class, args);
    }
}
