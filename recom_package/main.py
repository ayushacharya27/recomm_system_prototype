from recom_package.vector_store import store_reel



def main():

    audio_path = "/home/ayush/recommendation_system/audio_test/iris_goo_goo.mp3"

    caption = "sad vibe song"

    store_reel(
        audio_path=audio_path,
        caption=caption
    )


if __name__ == "__main__":
    main()