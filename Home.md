**Chỉ cần hiểu rõ hai yếu tố cốt lõi (đầu vào/đầu ra và hàm mất mát), bạn có thể tự tin và hào hứng bắt đầu hành trình xây dựng và huấn luyện các mô hình machine learning.**

LLM, tức là mô hình ngôn ngữ lớn (Large Language Model), về bản chất là một 'cao thủ đuổi hình bắt chữ token', nó liên tục dự đoán từ token tiếp theo. Cách thức suy luận và sinh văn bản này được gọi là mô hình tự hồi quy (autoregressive model), bởi vì đầu ra của mô hình sẽ trở thành đầu vào của vòng tiếp theo, tạo thành một vòng lặp.

Sơ đồ này minh họa cách một mô hình ngôn ngữ lớn (Large Language Model) hoạt động để dự đoán từng token (từ hoặc ký tự) trong một câu. Cụ thể, nó cho thấy quá trình mô hình dự đoán từng từ một dựa trên các từ đã có trước đó.

我 来 自 地 球 </s>  
Tôi đến từ Trái Đất </s>

我 → LLM → 来  
Tôi → LLM → đến

我 来 → LLM → 自  
Tôi đến → LLM → từ

我 来 自 → LLM → 地  
Tôi đến từ → LLM → Trái

我 来 自 地 → LLM → 球  
Tôi đến từ Trái → LLM → Đất

我 来 自 地 球 → LLM → </s>  
Tôi đến từ Trái Đất → LLM → </s>

Sơ đồ này minh họa cách mô hình ngôn ngữ lớn hoạt động theo kiểu tự hồi quy (autoregressive), tức là nó dự đoán từng token một dựa trên các token đã có trước đó. Đây là cách thức phổ biến trong các mô hình như GPT, giúp tạo ra văn bản một cách tuần tự và logic.

Hãy tưởng tượng một mô hình lớn ngẫu nhiên vừa mới ra đời, khi đối mặt với đầu vào, nó dự đoán ký tự tiếp theo một cách hoàn toàn ngẫu nhiên, giống như việc chỉ tay vào bảng từ vựng một cách tùy ý. Nó không hề biết gì về mối liên hệ giữa đầu vào và ký tự tiếp theo, giống như một đứa trẻ ngây thơ chưa hiểu chuyện.

Sơ đồ này minh họa một ví dụ về việc huấn luyện hoặc đánh giá một mô hình ngôn ngữ lớn (LLM). Nó so sánh đầu ra của mô hình với nhãn (label) mong đợi để đánh giá hiệu suất của mô hình.
Câu đầu vào là "我 来 自 地 球" (Tôi đến từ Trái Đất).
Mô hình dự đoán đầu ra là "来 自 月 球 </s>" (đến từ Mặt Trăng).
Nhãn chính xác là "来 自 地 球 </s>" (đến từ Trái Đất).

Input: 我  来  自  地  球  
Đầu vào: Tôi đến từ Trái Đất

输出: 来  自  月  球 </s>  
Đầu ra: đến từ Mặt Trăng </s>

Label: 来  自  地  球 </s>  
Nhãn: đến từ Trái Đất </s>

Sơ đồ này minh họa việc so sánh giữa đầu ra của mô hình và nhãn mong đợi, giúp đánh giá hiệu suất của mô hình. Trong trường hợp này, mô hình đã dự đoán sai một từ, cho thấy nó cần được cải thiện để đưa ra dự đoán chính xác hơn.

Vậy thì, nó học như thế nào? Trong cơ chế tự chú ý (self-attention), bằng cách thêm mặt nạ (mask) vào qk, sau khi áp dụng softmax, giá trị âm vô cực được chuyển thành 0, che giấu các nội dung sau ký tự thứ n. Như vậy, ký tự thứ n+1 ở đầu ra chỉ có thể tập trung vào n ký tự đầu tiên, giống như đeo một chiếc kính 'chỉ nhìn quá khứ'.

**Cơ chế tự chú ý - Self-Attention:** Là một cơ chế quan trọng trong các mô hình Transformer, giúp mô hình tập trung vào các phần quan trọng của dữ liệu đầu vào khi xử lý từng token.

**Thêm mặt nạ vào qk:** Trong quá trình tính toán self-attention, q (query) và k (key) được sử dụng để tính toán mức độ liên quan giữa các token. Mặt nạ (mask) được thêm vào để đảm bảo rằng mô hình chỉ tập trung vào các token trước đó, không "nhìn" được các token trong tương lai.

**Sau khi áp dụng softmax, giá trị âm vô cực được chuyển thành 0:** Khi áp dụng mặt nạ, các giá trị tương ứng với các token trong tương lai được đặt thành âm vô cực. Sau khi áp dụng hàm softmax, các giá trị này trở thành 0, có nghĩa là chúng không ảnh hưởng đến kết quả dự đoán.

**Che giấu các nội dung sau ký tự thứ n:** Điều này đảm bảo rằng khi dự đoán token thứ n+1, mô hình chỉ có thể "nhìn thấy" và sử dụng thông tin từ n token đầu tiên.
Giống như đeo một chiếc kính 'chỉ nhìn quá khứ': Hình ảnh này so sánh việc mô hình chỉ tập trung vào các token trước đó giống như việc đeo một chiếc kính chỉ cho phép nhìn về quá khứ, không thể nhìn thấy tương lai.


**Link gốc:** https://github.com/jingyaogong/minimind/wiki