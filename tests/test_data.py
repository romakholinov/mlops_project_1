from io import BytesIO

from train import read_data


def test_read_data_removes_duplicates():
    csv_data = BytesIO(
        b"listing_id,price\n"
        b"1,100\n"
        b"1,100\n"
        b"2,150\n"
    )

    data = read_data(csv_data)


    assert data.to_dict("records") == [
        {"listing_id": 1, "price": 100},
        {"listing_id": 2, "price": 150},
    ]
