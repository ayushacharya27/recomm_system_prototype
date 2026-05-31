from recom_package.vector_store import store_reel



def main():

    audio_path = ["/home/ayush/recommendation_system/audio_test/iris_cover.mp3","/home/ayush/recommendation_system/audio_test/madcon_beggin.mp3","/home/ayush/recommendation_system/audio_test/maneskin_beggin.mp3"]

    caption = "sad vibe song"

    for audio in audio_path:


        store_reel(
            audio_path=audio,
            caption=caption 
        )


if __name__ == "__main__":
    main()